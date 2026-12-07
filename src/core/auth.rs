// Copyright (c) 2026 Richard Albright and BenoDB Contributors.

//! Stateless authentication shared by the HTTP gateways (search, Flight SQL).
//!
//! Two modes, both of which avoid maintaining a user database:
//!
//! * **API key** — a shared secret compared in constant time (`BDB_API_KEY`).
//! * **JWT** — a bearer token verified against a shared secret (HS256,
//!   `BDB_JWT_SECRET`) or an RSA public key (RS256, `BDB_JWT_PUBLIC_KEY`,
//!   PEM). This is the "delegate to your IdP" path: the IdP signs, we only
//!   verify the signature and read `exp`/`nbf`/`aud`/`iss`/`sub` claims.
//!
//! When neither is configured the guard is a no-op; set `BDB_AUTH_REQUIRED=1`
//! to fail closed instead.

use base64::Engine as _;
use serde_json::Value;
use subtle::ConstantTimeEq;

/// Extract a credential from an `Authorization` header using RFC 9110
/// case-insensitive auth scheme matching (e.g. `Bearer`, `ApiKey`).
pub fn extract_auth_token<'a>(header_value: &'a str, schemes: &[&str]) -> Option<&'a str> {
    let (scheme, token) = header_value.trim_start().split_once(char::is_whitespace)?;
    if schemes.iter().any(|s| scheme.eq_ignore_ascii_case(s)) {
        let trimmed = token.trim();
        if !trimmed.is_empty() {
            return Some(trimmed);
        }
    }
    None
}

/// Extracted claims from an authenticated token.
#[derive(Clone, Debug, Default)]
pub struct AuthClaims {
    pub subject: String,
    pub roles: Vec<String>,
}

/// The actions a caller can request against the engine.
///
/// This is the single RBAC vocabulary both wire gateways evaluate. The role
/// bindings are fixed and documented rather than configurable, so a token
/// means the same thing on port 9200, 6333, and 50051:
///
/// | Role | `Read` | `Write` | `Admin` |
/// |:---|:---|:---|:---|
/// | `admin` | yes | yes | yes |
/// | `writer`, `editor` | yes | yes | no |
/// | any other authenticated principal | yes | no | no |
/// | unauthenticated | no | no | no |
///
/// Finer-grained schema/table permissions stay with the catalog policy layer
/// (`core::catalog::policy`); this model answers only "what may this
/// principal do to the engine".
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Action {
    /// Query, scan, and search operations.
    Read,
    /// Ingest, DML, DDL, and maintenance mutations.
    Write,
    /// Destructive or cluster-wide operations (drop, vacuum, snapshot
    /// expiry, role-gated endpoints).
    Admin,
}

impl AuthClaims {
    /// Whether this principal's role bindings permit `action`.
    pub fn can(&self, action: Action) -> bool {
        let is_admin = self.roles.iter().any(|r| r == "admin");
        let is_writer = self.roles.iter().any(|r| r == "writer" || r == "editor");
        match action {
            Action::Read => true,
            Action::Write => is_admin || is_writer,
            Action::Admin => is_admin,
        }
    }
}

/// Evaluate an optional set of verified claims against `action`.
///
/// `None` means the caller presented no valid credentials; the gateways pass
/// that only when authentication is disabled, and this function still rejects
/// `Write` and `Admin` so an anonymous caller can never mutate state through
/// a code path that forgot its own check.
pub fn authorize(claims: Option<&AuthClaims>, action: Action) -> Result<(), String> {
    match claims {
        Some(c) if c.can(action) => Ok(()),
        Some(c) => Err(format!(
            "principal '{}' is not authorized for {:?} (roles: {:?})",
            c.subject, action, c.roles
        )),
        None => Err(format!(
            "unauthenticated caller is not authorized for {action:?}"
        )),
    }
}

/// Authentication configuration, resolved once at startup.
#[derive(Clone, Default)]
pub struct AuthConfig {
    api_key: Option<String>,
    jwt_secret: Option<Vec<u8>>,
    jwt_public_key: Option<Vec<u8>>,
    jwt_audience: Option<String>,
    jwt_issuer: Option<String>,
    /// Fail closed when no credential is configured.
    required: bool,
    /// Exempt `/metrics` from auth (for an internal Prometheus scraper).
    metrics_public: bool,
}

impl AuthConfig {
    /// Build from environment variables.
    pub fn from_env() -> Self {
        let env_get = |name: &str| std::env::var(format!("BDB_{name}"));
        let truthy =
            |name: &str| matches!(env_get(name).as_deref(), Ok("1") | Ok("true") | Ok("yes"));
        let cfg = Self {
            api_key: env_get("API_KEY").ok().filter(|s| !s.is_empty()),
            jwt_secret: env_get("JWT_SECRET")
                .ok()
                .filter(|s| !s.is_empty())
                .map(|s| s.into_bytes()),
            jwt_public_key: env_get("JWT_PUBLIC_KEY")
                .ok()
                .filter(|s| !s.is_empty())
                .map(|s| s.into_bytes()),
            jwt_audience: env_get("JWT_AUDIENCE").ok().filter(|s| !s.is_empty()),
            jwt_issuer: env_get("JWT_ISSUER").ok().filter(|s| !s.is_empty()),
            required: truthy("AUTH_REQUIRED"),
            metrics_public: truthy("METRICS_PUBLIC"),
        };
        if (cfg.jwt_secret.is_some() || cfg.jwt_public_key.is_some())
            && (cfg.jwt_audience.is_none() || cfg.jwt_issuer.is_none())
        {
            tracing::warn!(
                audience_set = cfg.jwt_audience.is_some(),
                issuer_set = cfg.jwt_issuer.is_some(),
                "JWT authentication enabled without both BDB_JWT_AUDIENCE and BDB_JWT_ISSUER; any token signed by the configured key will be accepted regardless of audience/issuer"
            );
        }
        cfg
    }

    /// Whether any credential source is configured.
    pub fn enabled(&self) -> bool {
        self.api_key.is_some() || self.jwt_secret.is_some() || self.jwt_public_key.is_some()
    }

    /// Whether auth is required even when no credential is configured.
    pub fn required(&self) -> bool {
        self.required
    }

    /// Whether `/metrics` is exempt from auth.
    pub fn metrics_public(&self) -> bool {
        self.metrics_public
    }

    /// Override whether `/metrics` is exempt from auth (builder form).
    pub fn with_metrics_public(mut self, public: bool) -> Self {
        self.metrics_public = public;
        self
    }

    /// Builder: configure a shared API key programmatically (embedding/tests).
    pub fn with_api_key(mut self, key: impl Into<String>) -> Self {
        self.api_key = Some(key.into());
        self
    }

    /// Verify a bearer token (API key or JWT). Returns the claims on success.
    pub fn verify(&self, token: &str) -> Result<AuthClaims, String> {
        // API key first (constant-time).
        if let Some(expected) = &self.api_key {
            if expected.as_bytes().ct_eq(token.as_bytes()).into() {
                return Ok(AuthClaims {
                    subject: "api-key".to_string(),
                    roles: vec!["admin".to_string()],
                });
            }
        }
        // JWT.
        if self.jwt_secret.is_some() || self.jwt_public_key.is_some() {
            return self.verify_jwt(token);
        }
        Err("no credential configured".to_string())
    }

    fn verify_jwt(&self, token: &str) -> Result<AuthClaims, String> {
        let parts: Vec<&str> = token.split('.').collect();
        if parts.len() != 3 {
            return Err("malformed JWT".to_string());
        }
        let engine = base64::engine::general_purpose::URL_SAFE_NO_PAD;
        let header_bytes = engine
            .decode(parts[0])
            .map_err(|_| "bad JWT header encoding".to_string())?;
        let payload_bytes = engine
            .decode(parts[1])
            .map_err(|_| "bad JWT payload encoding".to_string())?;
        let signature = engine
            .decode(parts[2])
            .map_err(|_| "bad JWT signature encoding".to_string())?;

        let header: Value =
            serde_json::from_slice(&header_bytes).map_err(|_| "bad JWT header".to_string())?;
        let alg = header
            .get("alg")
            .and_then(|v| v.as_str())
            .ok_or_else(|| "JWT missing alg".to_string())?;

        let signing_input = format!("{}.{}", parts[0], parts[1]);
        match alg {
            "HS256" => {
                let secret = self
                    .jwt_secret
                    .as_ref()
                    .ok_or_else(|| "HS256 token but no BDB_JWT_SECRET".to_string())?;
                verify_hs256(secret, signing_input.as_bytes(), &signature)?;
            }
            "RS256" => {
                let pem = self
                    .jwt_public_key
                    .as_ref()
                    .ok_or_else(|| "RS256 token but no BDB_JWT_PUBLIC_KEY".to_string())?;
                verify_rs256(pem, signing_input.as_bytes(), &signature)?;
            }
            other => return Err(format!("unsupported JWT alg '{other}'")),
        }

        let claims: Value =
            serde_json::from_slice(&payload_bytes).map_err(|_| "bad JWT payload".to_string())?;
        self.check_claims(&claims)?;

        let subject = claims
            .get("sub")
            .and_then(|v| v.as_str())
            .unwrap_or("jwt")
            .to_string();

        let roles = claims
            .get("roles")
            .and_then(|v| v.as_array())
            .map(|arr| {
                arr.iter()
                    .filter_map(|v| v.as_str().map(|s| s.to_string()))
                    .collect()
            })
            .unwrap_or_default();

        Ok(AuthClaims { subject, roles })
    }

    fn check_claims(&self, claims: &Value) -> Result<(), String> {
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);

        let exp = claims
            .get("exp")
            .and_then(|v| v.as_f64())
            .map(|f| f as u64)
            .ok_or_else(|| "JWT missing exp claim".to_string())?;
        if now >= exp {
            return Err("JWT expired".to_string());
        }

        if let Some(nbf) = claims
            .get("nbf")
            .and_then(|v| v.as_f64().or_else(|| v.as_u64().map(|u| u as f64)))
            .map(|f| f as u64)
        {
            if now < nbf {
                return Err("JWT not yet valid".to_string());
            }
        }
        if let Some(expected) = &self.jwt_issuer {
            let iss = claims.get("iss").and_then(|v| v.as_str()).unwrap_or("");
            if iss != expected {
                return Err("JWT issuer mismatch".to_string());
            }
        }
        if let Some(expected) = &self.jwt_audience {
            let ok = match claims.get("aud") {
                Some(Value::String(s)) => s == expected,
                Some(Value::Array(a)) => a.iter().any(|v| v.as_str() == Some(expected.as_str())),
                _ => false,
            };
            if !ok {
                return Err("JWT audience mismatch".to_string());
            }
        }
        Ok(())
    }
}

/// HMAC-SHA256 verification (constant-time).
fn verify_hs256(secret: &[u8], signing_input: &[u8], signature: &[u8]) -> Result<(), String> {
    use hmac::{Hmac, Mac};
    use sha2::Sha256;
    let mut mac =
        Hmac::<Sha256>::new_from_slice(secret).map_err(|_| "invalid HMAC key".to_string())?;
    mac.update(signing_input);
    mac.verify_slice(signature)
        .map_err(|_| "JWT signature mismatch".to_string())
}

/// RSA PKCS#1 v1.5 SHA-256 verification using a PEM public key.
fn verify_rs256(pem: &[u8], signing_input: &[u8], signature: &[u8]) -> Result<(), String> {
    use ring::signature::{UnparsedPublicKey, RSA_PKCS1_2048_8192_SHA256};
    let der = pem_to_pkcs1_der(pem)?;
    let key = UnparsedPublicKey::new(&RSA_PKCS1_2048_8192_SHA256, der);
    key.verify(signing_input, signature)
        .map_err(|_| "JWT signature mismatch".to_string())
}

/// Extract the DER bytes from a PEM `PUBLIC KEY` (SPKI) or `RSA PUBLIC KEY` (PKCS#1) block,
/// unwrapping the outer SPKI ASN.1 envelope if present to yield raw PKCS#1 `RSAPublicKey` DER.
fn pem_to_pkcs1_der(pem: &[u8]) -> Result<Vec<u8>, String> {
    let raw_der = pem_to_der(pem)?;
    Ok(extract_pkcs1_from_spki(&raw_der))
}

/// Unwrap X.509 SubjectPublicKeyInfo (SPKI) to extract the inner PKCS#1 `RSAPublicKey` DER.
/// If the input is already PKCS#1 or not a valid SPKI sequence, returns the input bytes unmodified.
fn extract_pkcs1_from_spki(der: &[u8]) -> Vec<u8> {
    if der.is_empty() || der[0] != 0x30 {
        return der.to_vec();
    }
    let mut idx = 1;
    // Skip sequence length
    if idx < der.len() && der[idx] & 0x80 != 0 {
        let num_len_bytes = (der[idx] & 0x7F) as usize;
        if num_len_bytes > 4 {
            return der.to_vec();
        }
        idx = match idx.checked_add(1 + num_len_bytes) {
            Some(i) => i,
            None => return der.to_vec(),
        };
    } else {
        idx += 1;
    }
    if idx >= der.len() {
        return der.to_vec();
    }
    // If the first element is INTEGER (0x02), this is already an RSAPublicKey (modulus)
    if der[idx] == 0x02 {
        return der.to_vec();
    }
    // If first element is SEQUENCE (0x30), this is the AlgorithmIdentifier in SPKI
    if der[idx] == 0x30 {
        idx += 1;
        let mut alg_len = 0usize;
        if idx < der.len() && der[idx] & 0x80 != 0 {
            let alg_len_bytes = (der[idx] & 0x7F) as usize;
            if alg_len_bytes > 4 {
                return der.to_vec();
            }
            idx += 1;
            if idx + alg_len_bytes <= der.len() {
                for &b in &der[idx..idx + alg_len_bytes] {
                    alg_len = (alg_len << 8) | (b as usize);
                }
                idx = match idx
                    .checked_add(alg_len_bytes)
                    .and_then(|i| i.checked_add(alg_len))
                {
                    Some(i) => i,
                    None => return der.to_vec(),
                };
            } else {
                return der.to_vec();
            }
        } else if idx < der.len() {
            alg_len = der[idx] as usize;
            idx = match idx.checked_add(1).and_then(|i| i.checked_add(alg_len)) {
                Some(i) => i,
                None => return der.to_vec(),
            };
        } else {
            return der.to_vec();
        }

        // The next element in SPKI must be a BIT STRING (tag 0x03)
        if idx < der.len() && der[idx] == 0x03 {
            idx += 1;
            if idx < der.len() && der[idx] & 0x80 != 0 {
                let bs_len_bytes = (der[idx] & 0x7F) as usize;
                if bs_len_bytes > 4 {
                    return der.to_vec();
                }
                idx = match idx.checked_add(1 + bs_len_bytes) {
                    Some(i) => i,
                    None => return der.to_vec(),
                };
            } else {
                idx += 1;
            }
            // First byte of BIT STRING value is unused bits count (must be 0x00 for byte-aligned key)
            if idx < der.len() && der[idx] == 0x00 {
                idx += 1;
                // Verify inner byte stream starts with SEQUENCE (0x30) of RSAPublicKey
                if idx < der.len() && der[idx] == 0x30 {
                    return der[idx..].to_vec();
                }
            }
        }
    }
    der.to_vec()
}

/// Extract the DER bytes from a PEM `PUBLIC KEY` (SPKI) block.
fn pem_to_der(pem: &[u8]) -> Result<Vec<u8>, String> {
    let text = std::str::from_utf8(pem).map_err(|_| "public key is not UTF-8".to_string())?;
    let body: String = text
        .lines()
        .filter(|l| !l.starts_with("-----"))
        .collect::<Vec<_>>()
        .join("");
    base64::engine::general_purpose::STANDARD
        .decode(body.trim())
        .map_err(|_| "public key is not valid base64".to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Unified RBAC bindings (issue #134): one vocabulary for both gateways.
    #[test]
    fn role_bindings_are_uniform_across_actions() {
        let admin = AuthClaims {
            subject: "a".into(),
            roles: vec!["admin".into()],
        };
        let writer = AuthClaims {
            subject: "w".into(),
            roles: vec!["writer".into()],
        };
        let editor = AuthClaims {
            subject: "e".into(),
            roles: vec!["editor".into()],
        };
        let viewer = AuthClaims {
            subject: "v".into(),
            roles: vec!["viewer".into()],
        };

        for principal in [&admin, &writer, &editor, &viewer] {
            assert!(
                principal.can(Action::Read),
                "every authenticated principal reads"
            );
        }
        assert!(admin.can(Action::Write));
        assert!(writer.can(Action::Write));
        assert!(editor.can(Action::Write));
        assert!(!viewer.can(Action::Write));
        assert!(admin.can(Action::Admin));
        assert!(!writer.can(Action::Admin));
        assert!(!editor.can(Action::Admin));
        assert!(!viewer.can(Action::Admin));

        // An unauthenticated caller can never mutate, even through a code
        // path that forgot its own check.
        assert!(authorize(None, Action::Read).is_err());
        assert!(authorize(None, Action::Write).is_err());
        assert!(authorize(None, Action::Admin).is_err());
        assert!(authorize(Some(&viewer), Action::Write).is_err());
        assert!(authorize(Some(&writer), Action::Write).is_ok());
    }

    fn hs256_token(secret: &[u8], claims: &str) -> String {
        use hmac::{Hmac, Mac};
        use sha2::Sha256;
        let engine = base64::engine::general_purpose::URL_SAFE_NO_PAD;
        let header = engine.encode(br#"{"alg":"HS256","typ":"JWT"}"#);
        let payload = engine.encode(claims.as_bytes());
        let signing_input = format!("{header}.{payload}");
        let mut mac = Hmac::<Sha256>::new_from_slice(secret).unwrap();
        mac.update(signing_input.as_bytes());
        let sig = engine.encode(mac.finalize().into_bytes());
        format!("{signing_input}.{sig}")
    }

    #[test]
    fn api_key_constant_time_match() {
        let cfg = AuthConfig {
            api_key: Some("s3cret".to_string()),
            ..Default::default()
        };
        assert!(cfg.verify("s3cret").is_ok());
        assert!(cfg.verify("wrong").is_err());
    }

    #[test]
    fn hs256_round_trip_and_expiry() {
        let secret = b"top-secret";
        let cfg = AuthConfig {
            jwt_secret: Some(secret.to_vec()),
            ..Default::default()
        };
        let future = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_secs()
            + 3600;
        let good = hs256_token(secret, &format!(r#"{{"sub":"alice","exp":{future}}}"#));
        assert_eq!(cfg.verify(&good).unwrap().subject, "alice");

        let expired = hs256_token(secret, r#"{"sub":"bob","exp":1}"#);
        assert!(cfg.verify(&expired).is_err());

        let other = AuthConfig {
            jwt_secret: Some(b"different".to_vec()),
            ..Default::default()
        };
        assert!(other.verify(&good).is_err());
    }

    #[test]
    fn rbac_roles_extraction() {
        let secret = b"rbac-secret";
        let cfg = AuthConfig {
            jwt_secret: Some(secret.to_vec()),
            ..Default::default()
        };
        let future = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_secs()
            + 3600;

        // Test JWT with roles
        let token_with_roles = hs256_token(
            secret,
            &format!(
                r#"{{"sub":"charlie","exp":{},"roles":["admin","data_engineer"]}}"#,
                future
            ),
        );
        let claims = cfg.verify(&token_with_roles).unwrap();
        assert_eq!(claims.subject, "charlie");
        assert_eq!(claims.roles.len(), 2);
        assert!(claims.roles.contains(&"admin".to_string()));
        assert!(claims.roles.contains(&"data_engineer".to_string()));

        // Test JWT without roles gracefully falls back to empty roles
        let token_without_roles =
            hs256_token(secret, &format!(r#"{{"sub":"david","exp":{}}}"#, future));
        let claims = cfg.verify(&token_without_roles).unwrap();
        assert_eq!(claims.subject, "david");
        assert!(claims.roles.is_empty());
    }

    #[test]
    fn audience_and_issuer_enforced() {
        let secret = b"k";
        let cfg = AuthConfig {
            jwt_secret: Some(secret.to_vec()),
            jwt_audience: Some("benodb".to_string()),
            jwt_issuer: Some("https://idp.example".to_string()),
            ..Default::default()
        };
        let future = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_secs()
            + 60;
        let ok = hs256_token(
            secret,
            &format!(r#"{{"sub":"a","exp":{future},"aud":"benodb","iss":"https://idp.example"}}"#),
        );
        assert!(cfg.verify(&ok).is_ok());
        let bad_aud = hs256_token(
            secret,
            &format!(r#"{{"sub":"a","exp":{future},"aud":"other","iss":"https://idp.example"}}"#),
        );
        assert!(cfg.verify(&bad_aud).is_err());
    }

    #[test]
    fn rs256_verification_spki_and_pkcs1_keys() {
        let spki_pem = b"-----BEGIN PUBLIC KEY-----\n\
MIIBIjANBgkqhkiG9w0BAQEFAAOCAQ8AMIIBCgKCAQEApwD4V/nSZ7h22ivXgav+\n\
KAFw0WNoCHiW1K66ExAiaFpyyCXtQSxnQOf3cgWggOgbNad69ou+vTVkM2TI2yAR\n\
tuvh5kuKVUgVlUZpG8p9B1mxMrkFNrNTvHFx98Tcw9/UA+oCkakakwat28X4/r2c\n\
agNRklk3GUph2mjrc9Vjc62IPaz+Flvr3/2NmrlNAYXvXZmD+EvNhAC1oc4LlNKA\n\
TuOyptwcywscb9AtxLiS+flk2g4N79bJFEJmLdaKIWBCP6wzE/564wZ0DXPm4sfP\n\
nvdYaYCgIUf8CTjx9+eUNy+Vxyf6nJ86sVz+FVfUQ1HEXpUNshKRwUyPwf1YAqA0\n\
AQIDAQAB\n\
-----END PUBLIC KEY-----\n";

        let pkcs1_pem = b"-----BEGIN RSA PUBLIC KEY-----\n\
MIIBCgKCAQEApwD4V/nSZ7h22ivXgav+KAFw0WNoCHiW1K66ExAiaFpyyCXtQSxn\n\
QOf3cgWggOgbNad69ou+vTVkM2TI2yARtuvh5kuKVUgVlUZpG8p9B1mxMrkFNrNT\n\
vHFx98Tcw9/UA+oCkakakwat28X4/r2cagNRklk3GUph2mjrc9Vjc62IPaz+Flvr\n\
3/2NmrlNAYXvXZmD+EvNhAC1oc4LlNKATuOyptwcywscb9AtxLiS+flk2g4N79bJ\n\
FEJmLdaKIWBCP6wzE/564wZ0DXPm4sfPnvdYaYCgIUf8CTjx9+eUNy+Vxyf6nJ86\n\
sVz+FVfUQ1HEXpUNshKRwUyPwf1YAqA0AQIDAQAB\n\
-----END RSA PUBLIC KEY-----\n";

        let valid_token = "eyJhbGciOiAiUlMyNTYiLCAidHlwIjogIkpXVCJ9.\
eyJzdWIiOiAiYWxpY2UtcnNhIiwgImV4cCI6IDQxMDI0NDQ4MDAsICJyb2xlcyI6IFsiYWRtaW4iXX0.\
oPiXHM58B6WxeX--wnOJgykcfvJv5gud2NDVKvP_9T2c3d8ppehGt6fwdIKr9c62sKycpUsuEc-q4HNakLEjhs-Vk2eZ-7aDAZX3qQwc-d-ZyCgjSBcBfOf8HJX7Ut_U0kYQ5AEQR_FlHQTtGvncatJx4wGsn_lpWVeNc9DkVYRAW_oDnSvmGvrLG3iP0eEXu81kLVxkbYwJ-vUJjkn0wTQA_X9mIKhZvsReoWyHGpeo9DCecOh6vzMhyWGSvpMLqcDP0rrkIXGgZODoL9Zoljcu_3sEpEacrszWnzrrna0oEBAAHGprCmkB-I9W9FK0BPgij3APpUeNvKmnsr_2ew";

        let expired_token = "eyJhbGciOiAiUlMyNTYiLCAidHlwIjogIkpXVCJ9.\
eyJzdWIiOiAiYWxpY2UtcnNhIiwgImV4cCI6IDEwMDAwMDAwMDAsICJyb2xlcyI6IFsiYWRtaW4iXX0.\
gWlhp7n9xsFp60wNoai9RDrn9ObsC5EF8qTljz10qC3VhjcAGrNMHLLRwGlR17dlEr2zERHJcl83Rh4yJz9oQ-7vQQrJT-sTzHwWc4ozM3iyfh-J_Qrw44jtJ6OOS6aeIEsZCF96Y_m6cifAgJSCr5MYfQ08OUJviktcFYXeMLY015dCwjIRuwCj1Zu2ID9-5zeAtVgqiYezEqAT-c1_iqMCmEx7JPCMueCKNaakxKL44-dCQyROzGN2_xU5rwsJ--8zKkGgRECBKXrJLXH8dS5gumcziA34OToEVAF4HN7eX_lhSeNKY0peMWeMP345mo-PvTt8kcRG6x8y241DnA";

        // 1. Verify standard X.509 SPKI public key (as provided by IdPs / OpenSSL pubout)
        let cfg_spki = AuthConfig {
            jwt_public_key: Some(spki_pem.to_vec()),
            ..Default::default()
        };
        let claims = cfg_spki
            .verify(valid_token)
            .expect("SPKI key must successfully verify token");
        assert_eq!(claims.subject, "alice-rsa");
        assert_eq!(claims.roles, vec!["admin"]);

        // 2. Verify PKCS#1 RSA public key
        let cfg_pkcs1 = AuthConfig {
            jwt_public_key: Some(pkcs1_pem.to_vec()),
            ..Default::default()
        };
        let claims = cfg_pkcs1
            .verify(valid_token)
            .expect("PKCS#1 key must successfully verify token");
        assert_eq!(claims.subject, "alice-rsa");

        // 3. Verify corrupted token fails closed
        let tampered_token = format!("{valid_token}corrupted");
        assert!(cfg_spki.verify(&tampered_token).is_err());

        // 4. Verify expired token fails closed
        assert!(cfg_spki.verify(expired_token).is_err());
    }

    #[test]
    fn extract_auth_token_matches_scheme_case_insensitively() {
        assert_eq!(
            extract_auth_token("Bearer abc.def", &["Bearer"]),
            Some("abc.def")
        );
        assert_eq!(
            extract_auth_token("bearer   abc.def  ", &["Bearer"]),
            Some("abc.def")
        );
        assert_eq!(
            extract_auth_token("BEARER xyz", &["Bearer", "ApiKey"]),
            Some("xyz")
        );
        assert_eq!(
            extract_auth_token("apikey my-secret", &["Bearer", "ApiKey"]),
            Some("my-secret")
        );
        assert_eq!(extract_auth_token("Bearer   ", &["Bearer"]), None);
        assert_eq!(extract_auth_token("Basic dXNlcjpwYXNz", &["Bearer"]), None);
    }
}
