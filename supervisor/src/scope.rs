//! Deterministic scope enforcement for hosts and URLs.
//!
//! Default policy is deny. Callers resolve DNS themselves and pass the
//! addresses in, so every decision here is a pure function of its inputs.
//!
//! # Two phases, and DNS ordering
//!
//! Judging a target takes two steps, and the caller must never resolve a name
//! before the first one has succeeded.
//!
//! 1. [`Scope::authorize_url_name`] or [`Scope::authorize_host_name`] check
//!    everything that does not depend on addresses: URL prefilter, scheme,
//!    userinfo, port, host syntax, `localhost`, name rules and exclusions. They
//!    take no addresses, so a name outside the scope is refused before any DNS
//!    query for it exists. An IP literal needs no DNS, so it gets its complete
//!    decision here.
//! 2. Only after phase 1 returned `Ok(pending)` may the caller resolve
//!    `pending.host()`. [`PendingTarget::approve`] (or [`PendingHost::approve`])
//!    then judges the resolved addresses: forbidden ranges, CIDR exclusions,
//!    and an empty list is refused.
//!
//! Resolving first and checking afterwards leaks the name to the resolver
//! (and to whoever watches it) even for targets that end up refused, which is a
//! data channel the agent controls.
//!
//! ```
//! use std::net::IpAddr;
//! use supervisor::scope::Scope;
//!
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! let scope = Scope::new(&["vf.com"])?;
//! let pending = scope.authorize_url_name("https://vf.com/")?;
//! // Only now is it acceptable to resolve pending.host().
//! let ips: Vec<IpAddr> = vec!["93.184.216.34".parse()?];
//! let approved = pending.approve(&scope, &ips)?;
//! assert_eq!((approved.host.as_str(), approved.port), ("vf.com", 443));
//! # Ok(())
//! # }
//! ```
//!
//! [`Scope::authorize_url`], [`Scope::check_url`] and [`Scope::check_host`]
//! remain as one-shot wrappers over the two phases. Use them only when the
//! addresses are already known, for example in tests.
//!
//! # Rules
//!
//! * `vf.com`: exact domain, matches only itself.
//! * `*.vf.com`: any depth of subdomain, never `vf.com` itself. At least two
//!   labels must follow the wildcard (`*.com` is rejected).
//! * `203.0.113.0/24`, `2001:db8::/32`: CIDR ranges. A bare IP is a host range.
//! * `!<rule>`: exclusion, using the same three forms (`!admin.vf.com`,
//!   `!*.internal.vf.com`, `!10.1.0.0/16`).
//!
//! # Exclusions
//!
//! An exclusion always wins over an allow rule, whatever the order of the
//! rules: over exact and wildcard names, over explicit CIDR rules, and for IP
//! literals. `!*.x.com` excludes subdomains of `x.com` but not `x.com` itself.
//! An exclusion never allows anything: with only exclusions configured, every
//! host is still denied. Excluded CIDR ranges are matched against each
//! resolved address and also against any IPv4 address embedded in it
//! (IPv4-mapped, SIIT, NAT64, 6to4), so an exclusion cannot be bypassed by an
//! alternate encoding of the same address.
//!
//! # Address policy
//!
//! A host allowed by name is still denied when it has no resolved address or
//! when any resolved address is in a range forbidden by default, unless a CIDR
//! rule explicitly covers that address. CIDR rules do not pin names: a name
//! rule alone is enough for public addresses. IP literals (in a host or a URL)
//! are allowed only when an explicit CIDR rule covers them, and any addresses
//! passed alongside a literal are ignored.
//!
//! Forbidden by default, IPv4: `0.0.0.0/8`, `10.0.0.0/8`, `100.64.0.0/10`,
//! `127.0.0.0/8`, `169.254.0.0/16` (includes the cloud metadata address),
//! `172.16.0.0/12`, `192.0.0.0/24`, `192.88.99.0/24`, `192.168.0.0/16`,
//! `198.18.0.0/15`, `224.0.0.0/4`, `240.0.0.0/4`.
//!
//! Forbidden by default, IPv6: `::/96` (unspecified, loopback, IPv4
//! compatible), `100::/64` (discard), `2001::/32` (Teredo, the whole block),
//! `64:ff9b:1::/48` (local-use NAT64), `fc00::/7`, `fe80::/10`, `fec0::/10`,
//! `ff00::/8`. IPv6 addresses embedding an IPv4 address (`::ffff:a.b.c.d`,
//! `::ffff:0:a.b.c.d` SIIT, `64:ff9b::/96`, `2002::/16`) are also judged by the
//! embedded IPv4 address. Only the IPv4-mapped form is matched against
//! explicit IPv4 CIDR rules.
//!
//! The documentation and test ranges `203.0.113.0/24`, `198.51.100.0/24` and
//! `2001:db8::/32` are deliberately not forbidden.
//!
//! # Host syntax
//!
//! Hosts are lowercased, one trailing dot is removed, and the result must be
//! ASCII letters, digits and hyphens in labels of 1 to 63 characters that do
//! not start or end with a hyphen. The last label must start with a letter,
//! which rejects numeric tricks such as `2130706433` or `0x7f.1`. Empty input,
//! whitespace and control characters are rejected. `localhost` and
//! `*.localhost` are always denied.
//!
//! # IDN and punycode
//!
//! Internationalized names are not supported. Non-ASCII hosts and any label
//! starting with `xn--` are denied, and rules containing them are rejected at
//! construction. Allowing them safely needs a homograph policy this crate does
//! not have, so refusing is the default.
//!
//! # URLs
//!
//! [`Scope::authorize_url_name`] (and [`Scope::authorize_url`] on top of it)
//! accepts only `http` and `https`, no userinfo, and a port in the configured list
//! (default 80 and 443; a missing port means the scheme default).
//!
//! Before parsing, the whole input is rejected if it contains whitespace,
//! control characters, backslashes or any non-ASCII byte, and the authority
//! (between `//` and the first `/`, `?` or `#`) is rejected if it contains
//! `%`. Parsers disagree on these inputs, and they are how percent-encoded or
//! ideographic-dot hosts and IPv6 zone identifiers slip past naive checks.
//! `%` stays legal in the path, query and fragment.
//!
//! # Connecting without TOCTOU
//!
//! [`Approved`] (or [`ApprovedHost`]) is the only thing the caller should
//! connect with: dial exactly
//! `ips` on `port`, and use `host` for the `Host` header and TLS server name.
//! Resolving the name again, or re-parsing the URL string, reopens the gap
//! between the check and the connection.

use std::collections::HashSet;
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr};
use std::sync::atomic::{AtomicU64, Ordering};

use ipnet::IpNet;
use url::{Host, Url};

pub const DEFAULT_PORTS: [u16; 2] = [80, 443];

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Decision {
    Allow,
    Deny(String),
}

impl Decision {
    pub fn is_allow(&self) -> bool {
        matches!(self, Decision::Allow)
    }
}

/// A validated target. Connect to `ips` on `port` and nothing else.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Approved {
    /// Normalized host as parsed by the `url` crate. For an IP literal this is
    /// the address without brackets.
    pub host: String,
    /// Effective port (the scheme default when the URL has none).
    pub port: u16,
    /// Exactly the addresses that were validated, in the order given. For an
    /// IP literal, the literal itself.
    pub ips: Vec<IpAddr>,
}

#[derive(Debug, thiserror::Error)]
pub enum ScopeError {
    #[error("invalid scope rule {rule:?}: {reason}")]
    InvalidRule { rule: String, reason: &'static str },
}

#[derive(Debug, Clone, Default)]
struct RuleSet {
    exact: HashSet<String>,
    wildcard_suffixes: Vec<String>,
    cidrs: Vec<IpNet>,
}

enum Rule {
    Exact(String),
    Wildcard(String),
    Cidr(IpNet),
}

#[derive(Debug, Clone)]
pub struct Scope {
    id: u64,
    allow: RuleSet,
    exclude: RuleSet,
    ports: Vec<u16>,
}

static NEXT_SCOPE_ID: AtomicU64 = AtomicU64::new(1);

fn next_scope_id() -> u64 {
    NEXT_SCOPE_ID.fetch_add(1, Ordering::Relaxed)
}

fn normalize_domain(host: &str) -> Result<String, &'static str> {
    if host.is_empty() {
        return Err("empty host");
    }
    if host.chars().any(|c| c.is_control() || c.is_whitespace()) {
        return Err("control character or whitespace");
    }
    let lower = host.to_ascii_lowercase();
    let name = lower.strip_suffix('.').unwrap_or(&lower);
    if name.is_empty() {
        return Err("empty host");
    }
    if !name.is_ascii() {
        return Err("non-ASCII host (IDN) is not supported");
    }
    if name.len() > 253 {
        return Err("host too long");
    }
    for label in name.split('.') {
        if label.is_empty() {
            return Err("empty label");
        }
        if label.len() > 63 {
            return Err("label too long");
        }
        if !label
            .bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-')
        {
            return Err("invalid character in host");
        }
        if label.starts_with('-') || label.ends_with('-') {
            return Err("label starts or ends with a hyphen");
        }
        if label.starts_with("xn--") {
            return Err("punycode label is not supported");
        }
    }
    let starts_with_letter = name
        .rsplit('.')
        .next()
        .and_then(|l| l.bytes().next())
        .is_some_and(|b| b.is_ascii_lowercase());
    if !starts_with_letter {
        return Err("last label must start with a letter");
    }
    Ok(name.to_string())
}

fn parse_ip_literal(host: &str) -> Option<IpAddr> {
    let inner = host
        .strip_prefix('[')
        .and_then(|h| h.strip_suffix(']'))
        .unwrap_or(host);
    inner.parse().ok()
}

fn parse_rule(rule: &str) -> Result<Rule, &'static str> {
    if rule.contains('/') {
        rule.parse::<IpNet>()
            .map(Rule::Cidr)
            .map_err(|_| "invalid CIDR")
    } else if let Ok(ip) = rule.parse::<IpAddr>() {
        Ok(Rule::Cidr(IpNet::from(ip)))
    } else if let Some(rest) = rule.strip_prefix("*.") {
        let suffix = normalize_domain(rest)?;
        if !suffix.contains('.') {
            return Err("wildcard needs at least two labels after '*.'");
        }
        Ok(Rule::Wildcard(suffix))
    } else {
        normalize_domain(rule).map(Rule::Exact)
    }
}

fn wildcard_matches(name: &str, suffix: &str) -> bool {
    name.len() > suffix.len() + 1
        && name.ends_with(suffix)
        && name.as_bytes()[name.len() - suffix.len() - 1] == b'.'
}

impl RuleSet {
    fn insert(&mut self, rule: Rule) {
        match rule {
            Rule::Exact(name) => {
                self.exact.insert(name);
            }
            Rule::Wildcard(suffix) => self.wildcard_suffixes.push(suffix),
            Rule::Cidr(net) => self.cidrs.push(net),
        }
    }

    fn matches_name(&self, name: &str) -> bool {
        self.exact.contains(name)
            || self
                .wildcard_suffixes
                .iter()
                .any(|suffix| wildcard_matches(name, suffix))
    }
}

fn v4_forbidden(ip: Ipv4Addr) -> bool {
    // (network, prefix length)
    const RANGES: [(u32, u32); 12] = [
        (0x0000_0000, 8),  // 0.0.0.0/8
        (0x0A00_0000, 8),  // 10.0.0.0/8
        (0x6440_0000, 10), // 100.64.0.0/10
        (0x7F00_0000, 8),  // 127.0.0.0/8
        (0xA9FE_0000, 16), // 169.254.0.0/16
        (0xAC10_0000, 12), // 172.16.0.0/12
        (0xC000_0000, 24), // 192.0.0.0/24
        (0xC058_6300, 24), // 192.88.99.0/24
        (0xC0A8_0000, 16), // 192.168.0.0/16
        (0xC612_0000, 15), // 198.18.0.0/15
        (0xE000_0000, 4),  // 224.0.0.0/4
        (0xF000_0000, 4),  // 240.0.0.0/4
    ];
    let addr = u32::from(ip);
    RANGES.iter().any(|&(net, prefix)| {
        let mask = u32::MAX << (32 - prefix);
        addr & mask == net
    })
}

fn v6_forbidden(ip: Ipv6Addr) -> bool {
    const RANGES: [(u128, u32); 8] = [
        (0, 96),                      // ::/96
        (0x0100 << 112, 64),          // 100::/64
        (0x2001 << 112, 32),          // 2001::/32
        (0x0064_ff9b_0001 << 80, 48), // 64:ff9b:1::/48
        (0xFC00 << 112, 7),           // fc00::/7
        (0xFE80 << 112, 10),          // fe80::/10
        (0xFEC0 << 112, 10),          // fec0::/10
        (0xFF00 << 112, 8),           // ff00::/8
    ];
    let addr = u128::from(ip);
    RANGES.iter().any(|&(net, prefix)| {
        let mask = u128::MAX << (128 - prefix);
        addr & mask == net
    })
}

fn v4_from_segments(hi: u16, lo: u16) -> Ipv4Addr {
    Ipv4Addr::new((hi >> 8) as u8, hi as u8, (lo >> 8) as u8, lo as u8)
}

fn embedded_v4(ip: Ipv6Addr) -> Option<Ipv4Addr> {
    if let Some(v4) = ip.to_ipv4_mapped() {
        return Some(v4);
    }
    let s = ip.segments();
    if s[..6] == [0x64, 0xff9b, 0, 0, 0, 0] {
        return Some(v4_from_segments(s[6], s[7]));
    }
    if s[..6] == [0, 0, 0, 0, 0xffff, 0] {
        return Some(v4_from_segments(s[6], s[7]));
    }
    if s[0] == 0x2002 {
        return Some(v4_from_segments(s[1], s[2]));
    }
    None
}

fn forbidden_by_default(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(a) => v4_forbidden(a),
        IpAddr::V6(a) => v6_forbidden(a) || embedded_v4(a).is_some_and(v4_forbidden),
    }
}

/// Outcome of the name checks, shared by both pending types.
#[derive(Debug, Clone, PartialEq, Eq)]
struct NameCheck {
    scope_id: u64,
    host: String,
    literal: Option<IpAddr>,
}

impl NameCheck {
    fn approve(&self, scope: &Scope, resolved_ips: &[IpAddr]) -> Result<Vec<IpAddr>, String> {
        if scope.id != self.scope_id {
            return Err("pending target was issued by a different scope".to_string());
        }
        if let Some(ip) = self.literal {
            return Ok(vec![ip]);
        }
        let name = &self.host;
        if resolved_ips.is_empty() {
            return Err(format!("host {name} has no resolved addresses"));
        }
        for &ip in resolved_ips {
            if scope.excludes_ip(ip) {
                return Err(format!("host {name} resolves to {ip}, an excluded range"));
            }
            if !scope.explicitly_allows(ip) && forbidden_by_default(ip) {
                return Err(format!(
                    "host {name} resolves to {ip}, a forbidden range not explicitly allowed"
                ));
            }
        }
        Ok(resolved_ips.to_vec())
    }
}

/// A URL whose name passed phase 1. It can only be created by
/// [`Scope::authorize_url_name`] and only turned into an [`Approved`] by
/// [`PendingTarget::approve`].
///
/// ```
/// use supervisor::scope::Scope;
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let scope = Scope::new(&["vf.com"])?;
/// let pending = scope.authorize_url_name("http://VF.com./")?;
/// assert_eq!((pending.host(), pending.port()), ("vf.com", 80));
/// # Ok(())
/// # }
/// ```
///
/// The fields are private, so it cannot be built outside this module:
///
/// ```compile_fail
/// use supervisor::scope::PendingTarget;
///
/// let _forged = PendingTarget { port: 443 };
/// ```
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PendingTarget {
    check: NameCheck,
    port: u16,
}

impl PendingTarget {
    /// Normalized host. Resolve this, and only this, when it is a name.
    pub fn host(&self) -> &str {
        &self.check.host
    }

    /// Effective port (the scheme default when the URL has none).
    pub fn port(&self) -> u16 {
        self.port
    }

    /// Phase 2: judges the resolved addresses. For an IP literal the addresses
    /// are ignored and the literal itself is returned.
    ///
    /// `scope` must be the scope that issued this target.
    pub fn approve(self, scope: &Scope, resolved_ips: &[IpAddr]) -> Result<Approved, String> {
        let ips = self.check.approve(scope, resolved_ips)?;
        Ok(Approved {
            host: self.check.host,
            port: self.port,
            ips,
        })
    }
}

/// Host-only counterpart of [`Approved`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ApprovedHost {
    pub host: String,
    pub ips: Vec<IpAddr>,
}

/// A host whose name passed phase 1, created only by
/// [`Scope::authorize_host_name`].
///
/// ```compile_fail
/// use supervisor::scope::PendingHost;
///
/// let _forged = PendingHost {};
/// ```
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PendingHost {
    check: NameCheck,
}

impl PendingHost {
    /// Normalized host. Resolve this, and only this, when it is a name.
    pub fn host(&self) -> &str {
        &self.check.host
    }

    /// Phase 2, see [`PendingTarget::approve`].
    pub fn approve(self, scope: &Scope, resolved_ips: &[IpAddr]) -> Result<ApprovedHost, String> {
        let ips = self.check.approve(scope, resolved_ips)?;
        Ok(ApprovedHost {
            host: self.check.host,
            ips,
        })
    }
}

fn url_authority(url: &str) -> &str {
    url.split_once(':')
        .map_or("", |(_, rest)| rest)
        .trim_start_matches('/')
        .split(['/', '?', '#'])
        .next()
        .unwrap_or("")
}

impl Scope {
    pub fn new<S: AsRef<str>>(rules: &[S]) -> Result<Self, ScopeError> {
        let mut scope = Scope {
            id: next_scope_id(),
            allow: RuleSet::default(),
            exclude: RuleSet::default(),
            ports: DEFAULT_PORTS.to_vec(),
        };
        for rule in rules {
            scope.add_rule(rule.as_ref())?;
        }
        Ok(scope)
    }

    /// Replaces the allowed port list. The result is a new scope identity:
    /// targets issued by the previous configuration cannot be approved by it.
    pub fn with_ports(mut self, ports: &[u16]) -> Self {
        self.ports = ports.to_vec();
        self.id = next_scope_id();
        self
    }

    fn add_rule(&mut self, raw: &str) -> Result<(), ScopeError> {
        let (excluded, body) = match raw.strip_prefix('!') {
            Some(rest) => (true, rest),
            None => (false, raw),
        };
        let rule = parse_rule(body).map_err(|reason| ScopeError::InvalidRule {
            rule: raw.to_string(),
            reason,
        })?;
        if excluded {
            self.exclude.insert(rule);
        } else {
            self.allow.insert(rule);
        }
        Ok(())
    }

    fn explicitly_allows(&self, ip: IpAddr) -> bool {
        let mapped = match ip {
            IpAddr::V6(a) => a.to_ipv4_mapped().map(IpAddr::V4),
            IpAddr::V4(_) => None,
        };
        self.allow
            .cidrs
            .iter()
            .any(|net| net.contains(&ip) || mapped.is_some_and(|m| net.contains(&m)))
    }

    fn excludes_ip(&self, ip: IpAddr) -> bool {
        let embedded = match ip {
            IpAddr::V6(a) => embedded_v4(a).map(IpAddr::V4),
            IpAddr::V4(_) => None,
        };
        self.exclude
            .cidrs
            .iter()
            .any(|net| net.contains(&ip) || embedded.is_some_and(|e| net.contains(&e)))
    }

    fn judge_ip_literal(&self, ip: IpAddr) -> Result<(), String> {
        if self.excludes_ip(ip) {
            Err(format!("address {ip} is excluded"))
        } else if self.explicitly_allows(ip) {
            Ok(())
        } else if forbidden_by_default(ip) {
            Err(format!(
                "address {ip} is in a forbidden range and not explicitly allowed"
            ))
        } else {
            Err(format!("address {ip} is not in scope"))
        }
    }

    fn check_literal(&self, ip: IpAddr) -> Result<NameCheck, String> {
        self.judge_ip_literal(ip)?;
        Ok(NameCheck {
            scope_id: self.id,
            host: ip.to_string(),
            literal: Some(ip),
        })
    }

    fn check_name(&self, host: &str) -> Result<NameCheck, String> {
        if let Some(ip) = parse_ip_literal(host) {
            return self.check_literal(ip);
        }
        let name = normalize_domain(host).map_err(|reason| format!("invalid host: {reason}"))?;
        if name == "localhost" || name.ends_with(".localhost") {
            return Err("localhost is never allowed".to_string());
        }
        if self.exclude.matches_name(&name) {
            return Err(format!("host {name} is excluded"));
        }
        if !self.allow.matches_name(&name) {
            return Err(format!("host {name} is not in scope"));
        }
        Ok(NameCheck {
            scope_id: self.id,
            host: name,
            literal: None,
        })
    }

    /// Phase 1 for a bare hostname or IP literal. Takes no addresses, so the
    /// name is judged before any DNS query for it exists.
    pub fn authorize_host_name(&self, host: &str) -> Result<PendingHost, String> {
        Ok(PendingHost {
            check: self.check_name(host)?,
        })
    }

    /// Checks a hostname (or IP literal) together with its resolved addresses.
    ///
    /// One-shot wrapper over the two phases, for callers that already hold the
    /// addresses. Do not resolve a name just to call this.
    pub fn check_host(&self, host: &str, resolved_ips: &[IpAddr]) -> Decision {
        match self
            .authorize_host_name(host)
            .and_then(|pending| pending.approve(self, resolved_ips))
        {
            Ok(_) => Decision::Allow,
            Err(reason) => Decision::Deny(reason),
        }
    }

    /// Phase 1 for a URL. Takes no addresses, so the name is judged before any
    /// DNS query for it exists.
    ///
    /// `Err` carries the reason for the refusal.
    pub fn authorize_url_name(&self, url: &str) -> Result<PendingTarget, String> {
        if url
            .chars()
            .any(|c| c.is_control() || c.is_whitespace() || c == '\\')
        {
            return Err("url contains control, whitespace or backslash characters".to_string());
        }
        if !url.is_ascii() {
            return Err("url contains non-ASCII characters".to_string());
        }
        let authority = url_authority(url);
        if authority.contains('%') {
            return Err("percent sign in url authority is not allowed".to_string());
        }
        let parsed = Url::parse(url).map_err(|e| format!("unparsable url: {e}"))?;
        if !matches!(parsed.scheme(), "http" | "https") {
            return Err(format!("scheme {} is not allowed", parsed.scheme()));
        }
        if authority.contains('@') || !parsed.username().is_empty() || parsed.password().is_some() {
            return Err("userinfo in url is not allowed".to_string());
        }
        let port = match parsed.port_or_known_default() {
            Some(port) if self.ports.contains(&port) => port,
            Some(port) => return Err(format!("port {port} is not allowed")),
            None => return Err("url has no usable port".to_string()),
        };
        let check = match parsed.host() {
            Some(Host::Domain(domain)) => self.check_name(domain)?,
            Some(Host::Ipv4(ip)) => self.check_literal(IpAddr::V4(ip))?,
            Some(Host::Ipv6(ip)) => self.check_literal(IpAddr::V6(ip))?,
            None => return Err("url has no host".to_string()),
        };
        Ok(PendingTarget { check, port })
    }

    /// Validates a URL and returns the exact target to connect to.
    ///
    /// One-shot wrapper over the two phases, for callers that already hold the
    /// addresses. Do not resolve a name just to call this.
    pub fn authorize_url(&self, url: &str, resolved_ips: &[IpAddr]) -> Result<Approved, String> {
        self.authorize_url_name(url)?.approve(self, resolved_ips)
    }

    pub fn check_url(&self, url: &str, resolved_ips: &[IpAddr]) -> Decision {
        match self.authorize_url(url, resolved_ips) {
            Ok(_) => Decision::Allow,
            Err(reason) => Decision::Deny(reason),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const PUBLIC: &str = "93.184.216.34";

    fn ip(s: &str) -> IpAddr {
        s.parse().unwrap()
    }

    fn scope(rules: &[&str]) -> Scope {
        Scope::new(rules).unwrap()
    }

    fn vf() -> Scope {
        scope(&["vf.com", "*.example.com"])
    }

    #[track_caller]
    fn assert_allow(d: Decision) {
        assert_eq!(d, Decision::Allow);
    }

    #[track_caller]
    fn assert_deny(d: Decision) {
        assert!(matches!(d, Decision::Deny(_)), "expected Deny, got {d:?}");
    }

    #[test]
    fn default_policy_is_deny() {
        let empty = Scope::new::<&str>(&[]).unwrap();
        assert_deny(empty.check_host("vf.com", &[ip(PUBLIC)]));
        assert_deny(empty.check_url("https://vf.com/", &[ip(PUBLIC)]));
        assert_deny(empty.check_host(PUBLIC, &[]));
    }

    #[test]
    fn exact_domain_matches_only_itself() {
        let s = vf();
        assert_allow(s.check_host("vf.com", &[ip(PUBLIC)]));
        assert_deny(s.check_host("evil-vf.com", &[ip(PUBLIC)]));
        assert_deny(s.check_host("vf.com.evil.com", &[ip(PUBLIC)]));
        assert_deny(s.check_host("www.vf.com", &[ip(PUBLIC)]));
        assert_deny(s.check_host("xvf.com", &[ip(PUBLIC)]));
        assert_deny(s.check_host("vf.co", &[ip(PUBLIC)]));
    }

    #[test]
    fn userinfo_trick_is_denied() {
        let s = vf();
        assert_deny(s.check_url("https://vf.com@evil.com/", &[ip(PUBLIC)]));
        assert_deny(s.check_url("https://evil.com@vf.com/", &[ip(PUBLIC)]));
        assert_deny(s.check_url("https://user:pw@vf.com/", &[ip(PUBLIC)]));
        assert_deny(s.check_url("https://@vf.com/", &[ip(PUBLIC)]));
        assert_deny(s.check_host("vf.com@evil.com", &[ip(PUBLIC)]));
    }

    #[test]
    fn case_and_trailing_dot_are_normalized() {
        let s = vf();
        assert_allow(s.check_host("VF.COM.", &[ip(PUBLIC)]));
        assert_allow(s.check_host("Vf.Com", &[ip(PUBLIC)]));
        assert_allow(s.check_url("HTTPS://VF.COM./path", &[ip(PUBLIC)]));
        assert_deny(s.check_host("vf.com..", &[ip(PUBLIC)]));
        assert_deny(s.check_host(".vf.com", &[ip(PUBLIC)]));
        assert_deny(s.check_host(".", &[ip(PUBLIC)]));
    }

    #[test]
    fn wildcard_matches_subdomains_not_apex() {
        let s = vf();
        assert_allow(s.check_host("a.example.com", &[ip(PUBLIC)]));
        assert_allow(s.check_host("A.B.Example.COM.", &[ip(PUBLIC)]));
        assert_deny(s.check_host("example.com", &[ip(PUBLIC)]));
        assert_deny(s.check_host("evilexample.com", &[ip(PUBLIC)]));
        assert_deny(s.check_host("evil-example.com", &[ip(PUBLIC)]));
        assert_deny(s.check_host(".example.com", &[ip(PUBLIC)]));
        assert_deny(s.check_host("example.com.evil.com", &[ip(PUBLIC)]));
        assert_deny(s.check_host("a.example.com.evil.com", &[ip(PUBLIC)]));
    }

    #[test]
    fn invalid_host_strings_are_denied() {
        let s = vf();
        for host in [
            "",
            " ",
            " vf.com",
            "vf.com ",
            "vf .com",
            "vf.com\n",
            "vf.com\t",
            "vf\u{0}.com",
            "vf\u{7f}.com",
            "vf_com.com",
            "vf.com/",
            "vf.com:443",
            "-vf.com",
            "vf-.com",
        ] {
            assert_deny(s.check_host(host, &[ip(PUBLIC)]));
        }
    }

    #[test]
    fn ip_literal_needs_explicit_cidr() {
        let s = vf();
        assert_deny(s.check_url(&format!("https://{PUBLIC}/"), &[]));
        assert_deny(s.check_url(&format!("https://{PUBLIC}/"), &[ip(PUBLIC)]));
        assert_deny(s.check_host(PUBLIC, &[ip(PUBLIC)]));

        let s = scope(&["93.184.216.0/24", "2001:db8::/32"]);
        assert_allow(s.check_url(&format!("https://{PUBLIC}/"), &[]));
        assert_allow(s.check_url("https://[2001:db8::1]/", &[]));
        assert_allow(s.check_host("2001:db8::1", &[]));
        assert_deny(s.check_url("https://93.184.217.1/", &[]));
    }

    #[test]
    fn single_ip_rule_is_a_host_range() {
        let s = scope(&["203.0.113.5"]);
        assert_allow(s.check_host("203.0.113.5", &[]));
        assert_deny(s.check_host("203.0.113.6", &[]));
    }

    #[test]
    fn loopback_and_metadata_are_denied() {
        let s = vf();
        assert_deny(s.check_url("http://127.0.0.1/", &[]));
        assert_deny(s.check_url("http://[::1]/", &[]));
        assert_deny(s.check_url("http://169.254.169.254/latest/meta-data/", &[]));
        assert_deny(s.check_host("127.0.0.1", &[]));
        assert_deny(s.check_host("169.254.169.254", &[]));
        assert_deny(s.check_host("vf.com", &[ip("169.254.169.254")]));
    }

    #[test]
    fn numeric_host_tricks_are_denied() {
        let s = vf();
        for url in [
            "http://2130706433/",
            "http://0x7f.1/",
            "http://0x7f000001/",
            "http://127.1/",
            "http://0177.0.0.1/",
        ] {
            assert_deny(s.check_url(url, &[ip("127.0.0.1")]));
        }
        assert_deny(s.check_host("2130706433", &[ip("127.0.0.1")]));
        assert_deny(s.check_host("0x7f.1", &[ip("127.0.0.1")]));
        assert_deny(s.check_host("127.0.0.1.", &[ip("127.0.0.1")]));
    }

    #[test]
    fn ipv4_mapped_ipv6_is_judged_as_ipv4() {
        let s = vf();
        assert_deny(s.check_host("::ffff:127.0.0.1", &[]));
        assert_deny(s.check_host("[::ffff:127.0.0.1]", &[]));
        assert_deny(s.check_url("http://[::ffff:127.0.0.1]/", &[]));
        assert_deny(s.check_url("http://[::ffff:7f00:1]/", &[]));
        assert_deny(s.check_host("vf.com", &[ip("::ffff:127.0.0.1")]));
        assert_deny(s.check_host("vf.com", &[ip("::ffff:169.254.169.254")]));
        assert_deny(s.check_host("vf.com", &[ip("::ffff:10.1.2.3")]));
        assert_allow(s.check_host("vf.com", &[ip("::ffff:93.184.216.34")]));
    }

    #[test]
    fn ipv6_tunnel_prefixes_are_judged_by_embedded_ipv4() {
        let s = vf();
        assert_deny(s.check_host("vf.com", &[ip("64:ff9b::7f00:1")]));
        assert_deny(s.check_host("vf.com", &[ip("2002:7f00:1::")]));
        assert_deny(s.check_host("vf.com", &[ip("::7f00:1")]));
        assert_allow(s.check_host("vf.com", &[ip("64:ff9b::5db8:d822")]));
    }

    #[test]
    fn explicit_ipv4_cidr_covers_mapped_form() {
        let s = scope(&["10.0.0.0/8"]);
        assert_allow(s.check_host("::ffff:10.1.2.3", &[]));
        assert_allow(s.check_host("10.1.2.3", &[]));
    }

    #[test]
    fn named_host_resolving_to_internal_ip_is_denied() {
        let s = vf();
        for bad in [
            "127.0.0.1",
            "127.255.255.254",
            "10.0.0.1",
            "172.16.0.1",
            "172.31.255.255",
            "192.168.1.1",
            "169.254.1.1",
            "100.64.0.1",
            "0.0.0.0",
            "224.0.0.1",
            "255.255.255.255",
            "::",
            "::1",
            "fd00::1",
            "fc00::1",
            "fe80::1",
            "ff02::1",
        ] {
            assert_deny(s.check_host("vf.com", &[ip(bad)]));
        }
    }

    #[test]
    fn range_edges_are_exact() {
        let s = vf();
        assert_allow(s.check_host("vf.com", &[ip("172.15.255.255")]));
        assert_deny(s.check_host("vf.com", &[ip("172.16.0.0")]));
        assert_deny(s.check_host("vf.com", &[ip("172.31.255.255")]));
        assert_allow(s.check_host("vf.com", &[ip("172.32.0.0")]));
        assert_allow(s.check_host("vf.com", &[ip("100.63.255.255")]));
        assert_allow(s.check_host("vf.com", &[ip("100.128.0.0")]));
        assert_allow(s.check_host("vf.com", &[ip("198.20.0.0")]));
        assert_allow(s.check_host("vf.com", &[ip("2001:db8::1")]));
    }

    #[test]
    fn one_bad_address_among_good_ones_denies() {
        let s = vf();
        assert_deny(s.check_host("vf.com", &[ip(PUBLIC), ip("10.0.0.1")]));
        assert_deny(s.check_host("vf.com", &[ip("10.0.0.1"), ip(PUBLIC)]));
        assert_allow(s.check_host("vf.com", &[ip(PUBLIC), ip("2001:db8::1")]));
    }

    #[test]
    fn named_host_without_addresses_is_denied() {
        assert_deny(vf().check_host("vf.com", &[]));
    }

    #[test]
    fn explicit_cidr_overrides_forbidden_range() {
        let s = scope(&["vf.com", "10.0.0.0/8"]);
        assert_allow(s.check_host("vf.com", &[ip("10.1.2.3")]));
        assert_deny(s.check_host("vf.com", &[ip("192.168.1.1")]));
        assert_allow(s.check_host("10.1.2.3", &[]));

        let loopback = scope(&["127.0.0.0/8"]);
        assert_allow(loopback.check_host("127.0.0.1", &[]));
    }

    #[test]
    fn cidr_rules_do_not_pin_named_hosts_to_public_ranges() {
        let s = scope(&["vf.com", "203.0.113.0/24"]);
        assert_allow(s.check_host("vf.com", &[ip(PUBLIC)]));
    }

    #[test]
    fn idn_and_punycode_are_denied() {
        let s = vf();
        assert_deny(s.check_host("bücher.de", &[ip(PUBLIC)]));
        assert_deny(s.check_host("xn--bcher-kva.de", &[ip(PUBLIC)]));
        assert_deny(s.check_host("vf.xn--p1ai", &[ip(PUBLIC)]));
        // Cyrillic lookalike of the letter c.
        assert_deny(s.check_host("vf.\u{0441}om", &[ip(PUBLIC)]));
        assert_deny(s.check_url("https://bücher.de/", &[ip(PUBLIC)]));
        assert_deny(s.check_url("https://xn--bcher-kva.de/", &[ip(PUBLIC)]));
        assert_deny(s.check_url("https://vf.\u{0441}om/", &[ip(PUBLIC)]));
        assert!(Scope::new(&["bücher.de"]).is_err());
        assert!(Scope::new(&["xn--bcher-kva.de"]).is_err());
        assert!(Scope::new(&["*.xn--bcher-kva.de"]).is_err());
    }

    #[test]
    fn localhost_is_always_denied() {
        let s = vf();
        assert_deny(s.check_host("localhost", &[ip("127.0.0.1")]));
        assert_deny(s.check_host("LOCALHOST.", &[ip("127.0.0.1")]));
        assert_deny(s.check_host("foo.localhost", &[ip(PUBLIC)]));
        assert_deny(s.check_url("http://localhost/", &[ip("127.0.0.1")]));
        assert_deny(s.check_url("http://localhost:443/", &[ip(PUBLIC)]));

        let with_rule = scope(&["localhost", "*.localhost.dev"]);
        assert_deny(with_rule.check_host("localhost", &[ip("127.0.0.1")]));
        assert_deny(with_rule.check_host("localhost", &[ip(PUBLIC)]));
    }

    #[test]
    fn only_http_and_https_are_allowed() {
        let s = vf();
        assert_allow(s.check_url("http://vf.com/", &[ip(PUBLIC)]));
        assert_allow(s.check_url("https://vf.com/", &[ip(PUBLIC)]));
        for url in [
            "ftp://vf.com/",
            "file:///etc/passwd",
            "javascript:alert(1)",
            "gopher://vf.com/",
            "ws://vf.com/",
            "data:text/plain,hi",
            "vf.com",
            "//vf.com/",
            "",
        ] {
            assert_deny(s.check_url(url, &[ip(PUBLIC)]));
        }
    }

    #[test]
    fn ports_follow_the_configured_list() {
        let s = vf();
        assert_allow(s.check_url("https://vf.com/", &[ip(PUBLIC)]));
        assert_allow(s.check_url("https://vf.com:443/", &[ip(PUBLIC)]));
        assert_allow(s.check_url("http://vf.com:80/", &[ip(PUBLIC)]));
        assert_allow(s.check_url("https://vf.com:80/", &[ip(PUBLIC)]));
        assert_deny(s.check_url("https://vf.com:8443/", &[ip(PUBLIC)]));
        assert_deny(s.check_url("http://vf.com:22/", &[ip(PUBLIC)]));
        assert_deny(s.check_url("https://vf.com:0/", &[ip(PUBLIC)]));

        let custom = vf().with_ports(&[8443]);
        assert_allow(custom.check_url("https://vf.com:8443/", &[ip(PUBLIC)]));
        assert_deny(custom.check_url("https://vf.com/", &[ip(PUBLIC)]));

        let none = vf().with_ports(&[]);
        assert_deny(none.check_url("https://vf.com/", &[ip(PUBLIC)]));
    }

    #[test]
    fn url_parser_differential_tricks_are_denied() {
        let s = vf();
        assert_deny(s.check_url("https://vf.com\\@evil.com/", &[ip(PUBLIC)]));
        assert_deny(s.check_url("https://vf.com\t.evil.com/", &[ip(PUBLIC)]));
        assert_deny(s.check_url("https://vf.com\n.evil.com/", &[ip(PUBLIC)]));
        assert_deny(s.check_url(" https://vf.com/", &[ip(PUBLIC)]));
        assert_deny(s.check_url("https://vf.com /", &[ip(PUBLIC)]));
        assert_deny(s.check_url("https://vf.com:443@evil.com/", &[ip(PUBLIC)]));
        assert_deny(s.check_url("https://evil.com#@vf.com/", &[ip(PUBLIC)]));
        assert_deny(s.check_url("https://evil.com?@vf.com/", &[ip(PUBLIC)]));
        assert_deny(s.check_url("https://evil.com/@vf.com", &[ip(PUBLIC)]));
        assert_allow(s.check_url("https://vf.com/a@b?c=d@e#f@g", &[ip(PUBLIC)]));
    }

    #[test]
    fn url_host_is_checked_against_scope() {
        let s = vf();
        assert_deny(s.check_url("https://evil-vf.com/", &[ip(PUBLIC)]));
        assert_deny(s.check_url("https://vf.com.evil.com/", &[ip(PUBLIC)]));
        assert_deny(s.check_url("https://example.com/", &[ip(PUBLIC)]));
        assert_allow(s.check_url("https://x.example.com/", &[ip(PUBLIC)]));
        assert_deny(s.check_url("https://vf.com/", &[ip("10.0.0.1")]));
        assert_deny(s.check_url("https:///path", &[ip(PUBLIC)]));
        assert_deny(s.check_url("https://", &[ip(PUBLIC)]));
    }

    #[test]
    fn rules_are_validated_and_normalized() {
        for bad in [
            "",
            " ",
            "*",
            "*.",
            "*.com",
            "*.*.x.com",
            "a b.com",
            "10.0.0.0/33",
            "10.0.0.0/",
            "/8",
            "vf.com/24",
            "ex*mple.com",
            "vf..com",
            "-vf.com",
            "123",
            "1.2.3.4.5",
        ] {
            assert!(
                Scope::new(&[bad]).is_err(),
                "rule {bad:?} should be rejected"
            );
        }
        let s = scope(&["VF.COM.", "*.Example.COM."]);
        assert_allow(s.check_host("vf.com", &[ip(PUBLIC)]));
        assert_allow(s.check_host("a.example.com", &[ip(PUBLIC)]));
        assert_deny(s.check_host("example.com", &[ip(PUBLIC)]));
    }

    #[test]
    fn deny_reasons_are_informative() {
        let s = vf();
        match s.check_host("vf.com", &[ip("10.0.0.1")]) {
            Decision::Deny(reason) => assert!(reason.contains("10.0.0.1"), "{reason}"),
            Decision::Allow => panic!("expected Deny"),
        }
        match s.check_host("other.org", &[ip(PUBLIC)]) {
            Decision::Deny(reason) => assert!(reason.contains("not in scope"), "{reason}"),
            Decision::Allow => panic!("expected Deny"),
        }
    }

    fn forbidden(s: &str) -> bool {
        forbidden_by_default(ip(s))
    }

    #[test]
    fn exclusion_beats_wildcard_allow() {
        let s = scope(&["*.example.com", "!admin.example.com"]);
        assert_deny(s.check_host("admin.example.com", &[ip(PUBLIC)]));
        assert_allow(s.check_host("www.example.com", &[ip(PUBLIC)]));
        // An exact exclusion covers only that name.
        assert_allow(s.check_host("a.admin.example.com", &[ip(PUBLIC)]));
        assert_deny(s.check_url("https://admin.example.com/", &[ip(PUBLIC)]));
    }

    #[test]
    fn wildcard_exclusion_spares_its_apex() {
        let s = scope(&["*.example.com", "!*.internal.example.com"]);
        assert_deny(s.check_host("x.internal.example.com", &[ip(PUBLIC)]));
        assert_deny(s.check_host("a.b.internal.example.com", &[ip(PUBLIC)]));
        assert_allow(s.check_host("internal.example.com", &[ip(PUBLIC)]));
        assert_allow(s.check_host("www.example.com", &[ip(PUBLIC)]));
        assert_allow(s.check_host("xinternal.example.com", &[ip(PUBLIC)]));

        let both = scope(&["x.com", "*.x.com", "!*.x.com"]);
        assert_allow(both.check_host("x.com", &[ip(PUBLIC)]));
        assert_deny(both.check_host("a.x.com", &[ip(PUBLIC)]));
    }

    #[test]
    fn exclusion_beats_exact_allow_in_any_order() {
        assert_deny(scope(&["vf.com", "!vf.com"]).check_host("vf.com", &[ip(PUBLIC)]));
        assert_deny(scope(&["!vf.com", "vf.com"]).check_host("vf.com", &[ip(PUBLIC)]));
    }

    #[test]
    fn exclusion_normalizes_case_and_trailing_dot() {
        let s = scope(&["*.vf.com", "!ADMIN.vf.COM.", "!*.Dev.VF.com."]);
        assert_deny(s.check_host("admin.vf.com", &[ip(PUBLIC)]));
        assert_deny(s.check_host("Admin.VF.Com.", &[ip(PUBLIC)]));
        assert_deny(s.check_host("x.dev.vf.com", &[ip(PUBLIC)]));
        assert_deny(s.check_url("https://X.DEV.VF.COM./", &[ip(PUBLIC)]));
        assert_allow(s.check_host("dev.vf.com", &[ip(PUBLIC)]));
        assert_allow(s.check_host("www.vf.com", &[ip(PUBLIC)]));
    }

    #[test]
    fn excluded_cidr_inside_broader_cidr() {
        let s = scope(&["10.0.0.0/8", "!10.1.0.0/16"]);
        assert_allow(s.check_host("10.0.255.255", &[]));
        assert_deny(s.check_host("10.1.0.0", &[]));
        assert_deny(s.check_host("10.1.2.3", &[]));
        assert_deny(s.check_host("10.1.255.255", &[]));
        assert_allow(s.check_host("10.2.0.0", &[]));
        assert_allow(s.check_host("10.200.1.1", &[]));
        assert_deny(s.check_url("http://10.1.2.3/", &[]));
        assert_allow(s.check_url("http://10.2.3.4/", &[]));
    }

    #[test]
    fn exclusion_beats_explicit_cidr_for_named_hosts_and_literals() {
        let s = scope(&["vf.com", "10.0.0.0/8", "!10.1.0.0/16"]);
        assert_allow(s.check_host("vf.com", &[ip("10.2.3.4")]));
        assert_deny(s.check_host("vf.com", &[ip("10.1.2.3")]));
        assert_deny(s.check_host("vf.com", &[ip(PUBLIC), ip("10.1.2.3")]));

        let lit = scope(&["203.0.113.0/24", "!203.0.113.7"]);
        assert_deny(lit.check_host("203.0.113.7", &[]));
        assert_deny(lit.check_url("http://203.0.113.7/", &[]));
        assert_allow(lit.check_host("203.0.113.6", &[]));
        assert_allow(lit.check_host("203.0.113.8", &[]));

        let v6 = scope(&["vf.com", "!2001:db8:1::/48"]);
        assert_deny(v6.check_host("vf.com", &[ip("2001:db8:1::1")]));
        assert_deny(v6.check_url("http://[2001:db8:1::1]/", &[]));
        assert_allow(v6.check_host("vf.com", &[ip("2001:db8:2::1")]));
    }

    #[test]
    fn exclusion_beats_explicit_override_of_forbidden_range() {
        let s = scope(&["vf.com", "127.0.0.0/8", "!127.0.0.2"]);
        assert_allow(s.check_host("vf.com", &[ip("127.0.0.1")]));
        assert_deny(s.check_host("vf.com", &[ip("127.0.0.2")]));
        assert_deny(s.check_host("127.0.0.2", &[]));
    }

    #[test]
    fn excluded_ipv4_cannot_be_reached_through_alternate_encodings() {
        let s = scope(&["vf.com", "!203.0.113.0/24"]);
        assert_deny(s.check_host("vf.com", &[ip("203.0.113.5")]));
        assert_deny(s.check_host("vf.com", &[ip("::ffff:203.0.113.5")]));
        assert_deny(s.check_host("vf.com", &[ip("::ffff:0:cb00:7105")]));
        assert_deny(s.check_host("vf.com", &[ip("64:ff9b::cb00:7105")]));
        assert_deny(s.check_host("vf.com", &[ip("2002:cb00:7105::")]));
        assert_allow(s.check_host("vf.com", &[ip(PUBLIC)]));
        assert_allow(s.check_host("vf.com", &[ip("203.0.114.1")]));
    }

    #[test]
    fn exclusion_alone_never_allows() {
        let s = scope(&[
            "!vf.com",
            "!*.example.com",
            "!10.0.0.0/8",
            "!93.184.216.0/24",
        ]);
        assert_deny(s.check_host("vf.com", &[ip(PUBLIC)]));
        assert_deny(s.check_host("other.org", &[ip(PUBLIC)]));
        assert_deny(s.check_host("a.example.com", &[ip(PUBLIC)]));
        assert_deny(s.check_host("8.8.8.8", &[]));
        assert_deny(s.check_host("10.1.1.1", &[]));
        assert_deny(s.check_url("https://other.org/", &[ip("8.8.8.8")]));
        assert!(s
            .authorize_url("https://other.org/", &[ip("8.8.8.8")])
            .is_err());
    }

    #[test]
    fn exclusion_rules_are_validated() {
        for bad in [
            "!",
            "!!vf.com",
            "!*.com",
            "!10.0.0.0/33",
            "! vf.com",
            "!bücher.de",
        ] {
            assert!(
                Scope::new(&[bad]).is_err(),
                "rule {bad:?} should be rejected"
            );
        }
        assert!(Scope::new(&["!vf.com", "!*.vf.com", "!10.0.0.0/8", "!::1"]).is_ok());
    }

    #[test]
    fn exclusion_reasons_are_reported() {
        let s = scope(&["*.example.com", "!admin.example.com"]);
        match s.check_host("admin.example.com", &[ip(PUBLIC)]) {
            Decision::Deny(reason) => assert!(reason.contains("excluded"), "{reason}"),
            Decision::Allow => panic!("expected Deny"),
        }
    }

    #[test]
    fn url_prefilter_rejects_encoded_and_ideographic_hosts() {
        let s = vf();
        assert_deny(s.check_url("https://%76f.com/", &[ip(PUBLIC)]));
        assert_deny(s.check_url("https://vf\u{3002}com/", &[ip(PUBLIC)]));
        assert_deny(s.check_url("https://vf.com%2eevil.com/", &[ip(PUBLIC)]));
        assert_deny(s.check_url("http://[fe80::1%25eth0]/", &[]));
        assert_deny(s.check_url("https://vf.com:%34%34%33/", &[ip(PUBLIC)]));
        assert_deny(s.check_url("https://vf.com%/", &[ip(PUBLIC)]));
        assert_deny(s.check_url("https://vf.com/\u{e9}", &[ip(PUBLIC)]));
        assert_deny(s.check_url("https://vf.com/?q=\u{3002}", &[ip(PUBLIC)]));

        let zone = scope(&["fe80::/10"]);
        assert_deny(zone.check_url("http://[fe80::1%25eth0]/", &[]));
        assert_allow(zone.check_url("http://[fe80::1]/", &[]));
    }

    #[test]
    fn url_prefilter_reasons_are_specific() {
        let s = vf();
        let err = s
            .authorize_url("https://%76f.com/", &[ip(PUBLIC)])
            .unwrap_err();
        assert!(err.contains("percent"), "{err}");
        let err = s
            .authorize_url("https://vf\u{3002}com/", &[ip(PUBLIC)])
            .unwrap_err();
        assert!(err.contains("non-ASCII"), "{err}");
    }

    #[test]
    fn percent_is_still_legal_after_the_authority() {
        let s = vf();
        assert_allow(s.check_url("https://vf.com/a%20b", &[ip(PUBLIC)]));
        assert_allow(s.check_url("https://vf.com/?q=%41%42", &[ip(PUBLIC)]));
        assert_allow(s.check_url("https://vf.com/#frag%20ment", &[ip(PUBLIC)]));
        assert_allow(s.check_url("https://vf.com?q=%41", &[ip(PUBLIC)]));
        assert_allow(s.check_url("https://vf.com#%41", &[ip(PUBLIC)]));
    }

    #[test]
    fn authorize_url_returns_exactly_the_validated_ips() {
        let s = vf();
        let ips = [ip(PUBLIC), ip("2001:db8::1")];
        let approved = s.authorize_url("https://VF.COM./x?y=1", &ips).unwrap();
        assert_eq!(approved.host, "vf.com");
        assert_eq!(approved.port, 443);
        assert_eq!(approved.ips, ips.to_vec());

        let approved = s
            .authorize_url("http://a.b.example.com/", &ips[..1])
            .unwrap();
        assert_eq!(approved.host, "a.b.example.com");
        assert_eq!(approved.port, 80);
        assert_eq!(approved.ips, vec![ip(PUBLIC)]);
    }

    #[test]
    fn authorize_url_reports_the_effective_port() {
        let s = scope(&["vf.com"]).with_ports(&[80, 443, 8443]);
        let at = |url: &str| s.authorize_url(url, &[ip(PUBLIC)]).unwrap().port;
        assert_eq!(at("https://vf.com/"), 443);
        assert_eq!(at("http://vf.com/"), 80);
        assert_eq!(at("https://vf.com:8443/"), 8443);
        assert_eq!(at("http://vf.com:443/"), 443);
        assert_eq!(at("https://vf.com:80/"), 80);
        assert!(s
            .authorize_url("https://vf.com:22/", &[ip(PUBLIC)])
            .is_err());
    }

    #[test]
    fn authorize_url_for_ip_literals_returns_the_literal() {
        let s = scope(&["93.184.216.0/24", "2001:db8::/32"]);
        let approved = s
            .authorize_url("https://93.184.216.34/", &[ip("10.0.0.1")])
            .unwrap();
        assert_eq!(approved.host, "93.184.216.34");
        assert_eq!(approved.port, 443);
        assert_eq!(approved.ips, vec![ip("93.184.216.34")]);

        let approved = s.authorize_url("http://[2001:db8::1]:80/", &[]).unwrap();
        assert_eq!(approved.host, "2001:db8::1");
        assert_eq!(approved.port, 80);
        assert_eq!(approved.ips, vec![ip("2001:db8::1")]);

        let approved = s.authorize_url("http://[2001:DB8:0:0::1]/", &[]).unwrap();
        assert_eq!(approved.host, "2001:db8::1");
    }

    #[test]
    fn authorize_url_does_not_dedupe_or_reorder_ips() {
        let s = vf();
        let ips = [ip("2001:db8::1"), ip(PUBLIC), ip("2001:db8::1")];
        let approved = s.authorize_url("https://vf.com/", &ips).unwrap();
        assert_eq!(approved.ips, ips.to_vec());
    }

    #[test]
    fn check_wrappers_agree_with_authorize() {
        let s = scope(&["vf.com", "*.example.com", "!bad.example.com", "10.0.0.0/8"]);
        let cases: [(&str, Vec<IpAddr>); 12] = [
            ("https://vf.com/", vec![ip(PUBLIC)]),
            ("https://vf.com/", vec![]),
            ("https://vf.com/", vec![ip("127.0.0.1")]),
            ("https://bad.example.com/", vec![ip(PUBLIC)]),
            ("https://ok.example.com:8443/", vec![ip(PUBLIC)]),
            ("http://10.1.2.3/", vec![]),
            ("http://8.8.8.8/", vec![]),
            ("ftp://vf.com/", vec![ip(PUBLIC)]),
            ("https://vf.com@evil.com/", vec![ip(PUBLIC)]),
            ("https://%76f.com/", vec![ip(PUBLIC)]),
            ("https://vf.com/\u{e9}", vec![ip(PUBLIC)]),
            ("not a url", vec![]),
        ];
        for (url, ips) in cases {
            match (s.authorize_url(url, &ips), s.check_url(url, &ips)) {
                (Ok(_), Decision::Allow) => {}
                (Err(reason), Decision::Deny(denied)) => assert_eq!(reason, denied, "{url}"),
                (a, b) => panic!("{url}: authorize {a:?} disagrees with check {b:?}"),
            }
        }
        for host in ["vf.com", "bad.example.com", "10.1.2.3", "", "VF.COM."] {
            let ips = [ip(PUBLIC)];
            let two_phase = s
                .authorize_host_name(host)
                .and_then(|pending| pending.approve(&s, &ips));
            match (two_phase, s.check_host(host, &ips)) {
                (Ok(_), Decision::Allow) => {}
                (Err(reason), Decision::Deny(denied)) => assert_eq!(reason, denied, "{host}"),
                (a, b) => panic!("{host}: authorize {a:?} disagrees with check {b:?}"),
            }
        }
    }

    #[test]
    fn ipv4_6to4_relay_anycast_edges() {
        assert!(!forbidden("192.88.98.255"));
        assert!(forbidden("192.88.99.0"));
        assert!(forbidden("192.88.99.255"));
        assert!(!forbidden("192.88.100.0"));
    }

    #[test]
    fn teredo_block_edges() {
        assert!(!forbidden("2000:ffff:ffff:ffff:ffff:ffff:ffff:ffff"));
        assert!(forbidden("2001::"));
        assert!(forbidden("2001:0:ffff:ffff:ffff:ffff:ffff:ffff"));
        assert!(!forbidden("2001:1::"));
        assert_deny(vf().check_host("vf.com", &[ip("2001:0:4136:e378:8000:63bf:3fff:fdd2")]));
    }

    #[test]
    fn local_use_nat64_edges() {
        assert!(!forbidden("64:ff9b:0:ffff:ffff:ffff:ffff:ffff"));
        assert!(forbidden("64:ff9b:1::"));
        assert!(forbidden("64:ff9b:1:ffff:ffff:ffff:ffff:ffff"));
        assert!(!forbidden("64:ff9b:2::"));
    }

    #[test]
    fn discard_prefix_edges() {
        assert!(!forbidden("ff:ffff:ffff:ffff:ffff:ffff:ffff:ffff"));
        assert!(forbidden("100::"));
        assert!(forbidden("100::ffff:ffff:ffff:ffff"));
        assert!(!forbidden("100:0:0:1::"));
        assert!(!forbidden("101::"));
    }

    #[test]
    fn siit_is_judged_by_embedded_ipv4() {
        assert!(forbidden("::ffff:0:7f00:1"));
        assert!(forbidden("::ffff:0:a00:1"));
        assert!(forbidden("::ffff:0:ffff:ffff"));
        assert!(!forbidden("::ffff:0:5db8:d822"));
        // Just outside the SIIT /96.
        assert!(!forbidden("::ffff:1:7f00:1"));
        assert!(!forbidden("::fffe:0:7f00:1"));
        assert_deny(vf().check_host("vf.com", &[ip("::ffff:0:7f00:1")]));
        assert_allow(vf().check_host("vf.com", &[ip("::ffff:0:5db8:d822")]));
    }

    #[test]
    fn documentation_ranges_stay_allowed() {
        for edge in [
            "203.0.112.255",
            "203.0.113.0",
            "203.0.113.255",
            "203.0.114.0",
            "198.51.99.255",
            "198.51.100.0",
            "198.51.100.255",
            "198.51.101.0",
            "2001:db8::",
            "2001:db8:ffff:ffff:ffff:ffff:ffff:ffff",
        ] {
            assert!(!forbidden(edge), "{edge} must not be forbidden");
            assert_allow(vf().check_host("vf.com", &[ip(edge)]));
        }
    }

    /// Frozen copy of the one-phase implementation, kept as the reference for
    /// the differential test. It must not be edited to follow the new code.
    mod legacy {
        use super::*;

        type Authorized = (String, Vec<IpAddr>);

        fn authorize_ip_literal(scope: &Scope, ip: IpAddr) -> Result<Authorized, String> {
            if scope.excludes_ip(ip) {
                Err(format!("address {ip} is excluded"))
            } else if scope.explicitly_allows(ip) {
                Ok((ip.to_string(), vec![ip]))
            } else if forbidden_by_default(ip) {
                Err(format!(
                    "address {ip} is in a forbidden range and not explicitly allowed"
                ))
            } else {
                Err(format!("address {ip} is not in scope"))
            }
        }

        pub fn authorize_host(
            scope: &Scope,
            host: &str,
            resolved_ips: &[IpAddr],
        ) -> Result<Authorized, String> {
            if let Some(ip) = parse_ip_literal(host) {
                return authorize_ip_literal(scope, ip);
            }
            let name =
                normalize_domain(host).map_err(|reason| format!("invalid host: {reason}"))?;
            if name == "localhost" || name.ends_with(".localhost") {
                return Err("localhost is never allowed".to_string());
            }
            if scope.exclude.matches_name(&name) {
                return Err(format!("host {name} is excluded"));
            }
            if !scope.allow.matches_name(&name) {
                return Err(format!("host {name} is not in scope"));
            }
            if resolved_ips.is_empty() {
                return Err(format!("host {name} has no resolved addresses"));
            }
            for &ip in resolved_ips {
                if scope.excludes_ip(ip) {
                    return Err(format!("host {name} resolves to {ip}, an excluded range"));
                }
                if !scope.explicitly_allows(ip) && forbidden_by_default(ip) {
                    return Err(format!(
                        "host {name} resolves to {ip}, a forbidden range not explicitly allowed"
                    ));
                }
            }
            Ok((name, resolved_ips.to_vec()))
        }

        pub fn authorize_url(
            scope: &Scope,
            url: &str,
            resolved_ips: &[IpAddr],
        ) -> Result<Approved, String> {
            if url
                .chars()
                .any(|c| c.is_control() || c.is_whitespace() || c == '\\')
            {
                return Err("url contains control, whitespace or backslash characters".to_string());
            }
            if !url.is_ascii() {
                return Err("url contains non-ASCII characters".to_string());
            }
            let authority = url_authority(url);
            if authority.contains('%') {
                return Err("percent sign in url authority is not allowed".to_string());
            }
            let parsed = Url::parse(url).map_err(|e| format!("unparsable url: {e}"))?;
            if !matches!(parsed.scheme(), "http" | "https") {
                return Err(format!("scheme {} is not allowed", parsed.scheme()));
            }
            if authority.contains('@')
                || !parsed.username().is_empty()
                || parsed.password().is_some()
            {
                return Err("userinfo in url is not allowed".to_string());
            }
            let port = match parsed.port_or_known_default() {
                Some(port) if scope.ports.contains(&port) => port,
                Some(port) => return Err(format!("port {port} is not allowed")),
                None => return Err("url has no usable port".to_string()),
            };
            let (host, ips) = match parsed.host() {
                Some(Host::Domain(domain)) => authorize_host(scope, domain, resolved_ips)?,
                Some(Host::Ipv4(ip)) => authorize_ip_literal(scope, IpAddr::V4(ip))?,
                Some(Host::Ipv6(ip)) => authorize_ip_literal(scope, IpAddr::V6(ip))?,
                None => return Err("url has no host".to_string()),
            };
            Ok(Approved { host, port, ips })
        }
    }

    fn ips(list: &[&str]) -> Vec<IpAddr> {
        list.iter().map(|s| ip(s)).collect()
    }

    fn rich() -> Scope {
        scope(&[
            "vf.com",
            "*.example.com",
            "!admin.example.com",
            "!*.internal.example.com",
            "10.0.0.0/8",
            "!10.1.0.0/16",
            "93.184.216.0/24",
            "2001:db8::/32",
            "!2001:db8:1::/48",
            "127.0.0.0/8",
            "!127.0.0.2",
        ])
        .with_ports(&[80, 443, 8443])
    }

    fn differential_scopes() -> Vec<(&'static str, Scope)> {
        vec![
            ("empty", Scope::new::<&str>(&[]).unwrap()),
            ("vf", vf()),
            ("rich", rich()),
        ]
    }

    #[test]
    fn two_phase_api_matches_the_one_phase_reference_on_urls() {
        let cases: Vec<(&str, Vec<IpAddr>)> = vec![
            ("https://vf.com/", ips(&[PUBLIC])),
            ("https://vf.com/", ips(&[])),
            ("https://vf.com/", ips(&["10.0.0.1"])),
            ("https://vf.com/", ips(&[PUBLIC, "10.0.0.1"])),
            ("https://vf.com/", ips(&["::ffff:127.0.0.1"])),
            ("https://vf.com/", ips(&["64:ff9b::7f00:1"])),
            (
                "https://vf.com/",
                ips(&["2001:0:4136:e378:8000:63bf:3fff:fdd2"]),
            ),
            ("https://vf.com/", ips(&["2001:db8::1"])),
            ("https://vf.com/", ips(&["2001:db8:1::1"])),
            ("https://vf.com/", ips(&["10.1.2.3"])),
            ("https://vf.com/", ips(&["127.0.0.2"])),
            ("https://VF.COM./x", ips(&[PUBLIC])),
            ("https://evil-vf.com/", ips(&[PUBLIC])),
            ("https://vf.com.evil.com/", ips(&[PUBLIC])),
            ("https://vf.com@evil.com/", ips(&[PUBLIC])),
            ("https://user:pw@vf.com/", ips(&[PUBLIC])),
            ("https://a.example.com/", ips(&[PUBLIC])),
            ("https://example.com/", ips(&[PUBLIC])),
            ("https://admin.example.com/", ips(&[PUBLIC])),
            ("https://x.internal.example.com/", ips(&[PUBLIC])),
            ("http://93.184.216.34/", ips(&[])),
            ("http://93.184.216.34/", ips(&["10.0.0.1"])),
            ("http://10.1.2.3/", ips(&[])),
            ("http://10.2.3.4/", ips(&[])),
            ("http://127.0.0.1/", ips(&[])),
            ("http://127.0.0.2/", ips(&[])),
            ("http://[::1]/", ips(&[])),
            ("http://[2001:db8::1]/", ips(&[])),
            ("http://[2001:db8:1::1]/", ips(&[])),
            ("http://[::ffff:127.0.0.1]/", ips(&[])),
            ("http://2130706433/", ips(&["127.0.0.1"])),
            ("http://169.254.169.254/", ips(&[])),
            ("ftp://vf.com/", ips(&[PUBLIC])),
            ("https://vf.com:8443/", ips(&[PUBLIC])),
            ("https://vf.com:22/", ips(&[PUBLIC])),
            ("https://%76f.com/", ips(&[PUBLIC])),
            ("https://vf\u{3002}com/", ips(&[PUBLIC])),
            ("https://vf.com/a%20b", ips(&[PUBLIC])),
            ("http://[fe80::1%25eth0]/", ips(&[])),
            ("https://localhost/", ips(&["127.0.0.1"])),
            ("https://foo.localhost/", ips(&[PUBLIC])),
            ("https://vf.com\\@evil.com/", ips(&[PUBLIC])),
            ("https://xn--bcher-kva.de/", ips(&[PUBLIC])),
            ("https:///path", ips(&[PUBLIC])),
            ("not a url", ips(&[])),
            ("", ips(&[])),
        ];
        assert!(cases.len() >= 30);
        for (name, s) in differential_scopes() {
            for (url, addrs) in &cases {
                let old = legacy::authorize_url(&s, url, addrs);
                let new = s.authorize_url(url, addrs);
                assert_eq!(old, new, "scope {name}, url {url:?}, ips {addrs:?}");

                let composed = s
                    .authorize_url_name(url)
                    .and_then(|pending| pending.approve(&s, addrs));
                assert_eq!(old, composed, "scope {name}, url {url:?}, ips {addrs:?}");

                let decision = match &old {
                    Ok(_) => Decision::Allow,
                    Err(reason) => Decision::Deny(reason.clone()),
                };
                assert_eq!(
                    decision,
                    s.check_url(url, addrs),
                    "scope {name}, url {url:?}"
                );
            }
        }
    }

    #[test]
    fn two_phase_api_matches_the_one_phase_reference_on_hosts() {
        let cases: Vec<(&str, Vec<IpAddr>)> = vec![
            ("vf.com", ips(&[PUBLIC])),
            ("vf.com", ips(&[])),
            ("VF.COM.", ips(&[PUBLIC])),
            ("vf.com", ips(&["169.254.169.254"])),
            ("vf.com", ips(&["fd00::1"])),
            ("vf.com", ips(&["::ffff:10.1.2.3"])),
            ("vf.com", ips(&["::ffff:0:7f00:1"])),
            ("vf.com", ips(&[PUBLIC, "2001:db8::1"])),
            ("vf.com", ips(&["2001:db8::1", PUBLIC, "2001:db8::1"])),
            ("evil-vf.com", ips(&[PUBLIC])),
            ("vf.com.evil.com", ips(&[PUBLIC])),
            ("vf.com@evil.com", ips(&[PUBLIC])),
            ("a.example.com", ips(&[PUBLIC])),
            ("A.B.Example.COM.", ips(&[PUBLIC])),
            ("example.com", ips(&[PUBLIC])),
            ("admin.example.com", ips(&[PUBLIC])),
            ("x.internal.example.com", ips(&[PUBLIC])),
            ("internal.example.com", ips(&[PUBLIC])),
            ("localhost", ips(&["127.0.0.1"])),
            ("foo.localhost", ips(&[PUBLIC])),
            ("", ips(&[PUBLIC])),
            (" vf.com", ips(&[PUBLIC])),
            ("vf.com\n", ips(&[PUBLIC])),
            ("vf_com.com", ips(&[PUBLIC])),
            ("b\u{fc}cher.de", ips(&[PUBLIC])),
            ("xn--bcher-kva.de", ips(&[PUBLIC])),
            ("93.184.216.34", ips(&[])),
            ("10.1.2.3", ips(&[])),
            ("10.2.3.4", ips(&[])),
            ("127.0.0.1", ips(&[])),
            ("127.0.0.2", ips(&[])),
            ("169.254.169.254", ips(&[])),
            ("::1", ips(&[])),
            ("[::1]", ips(&[])),
            ("2001:db8::1", ips(&[])),
            ("2001:db8:1::1", ips(&[])),
            ("::ffff:127.0.0.1", ips(&[])),
            ("2130706433", ips(&["127.0.0.1"])),
            ("0x7f.1", ips(&["127.0.0.1"])),
        ];
        assert!(cases.len() >= 30);
        for (name, s) in differential_scopes() {
            for (host, addrs) in &cases {
                let old = legacy::authorize_host(&s, host, addrs);
                let composed = s
                    .authorize_host_name(host)
                    .and_then(|pending| pending.approve(&s, addrs));
                match (&old, &composed) {
                    (Ok((h, i)), Ok(approved)) => {
                        assert_eq!(h, &approved.host, "scope {name}, host {host:?}");
                        assert_eq!(i, &approved.ips, "scope {name}, host {host:?}");
                    }
                    (Err(a), Err(b)) => assert_eq!(a, b, "scope {name}, host {host:?}"),
                    _ => panic!("scope {name}, host {host:?}: {old:?} vs {composed:?}"),
                }
                let decision = match &old {
                    Ok(_) => Decision::Allow,
                    Err(reason) => Decision::Deny(reason.clone()),
                };
                assert_eq!(
                    decision,
                    s.check_host(host, addrs),
                    "scope {name}, host {host:?}"
                );
            }
        }
    }

    #[test]
    fn phase_one_refuses_names_without_being_given_any_address() {
        let s = rich();
        for url in [
            "https://evil.com/",
            "https://evil-vf.com/",
            "https://vf.com.evil.com/",
            "https://example.com/",
            "https://admin.example.com/",
            "https://x.internal.example.com/",
            "https://localhost/",
            "https://foo.localhost/",
            "ftp://vf.com/",
            "https://vf.com:22/",
            "https://u@vf.com/",
            "https://%76f.com/",
            "https://xn--bcher-kva.de/",
            "http://93.184.217.1/",
            "http://10.1.2.3/",
            "http://127.0.0.2/",
        ] {
            assert!(s.authorize_url_name(url).is_err(), "{url}");
        }
        for host in [
            "evil.com",
            "evil-vf.com",
            "example.com",
            "admin.example.com",
            "localhost",
            "",
            "bad host",
            "10.1.2.3",
        ] {
            assert!(s.authorize_host_name(host).is_err(), "{host:?}");
        }

        let err = s.authorize_url_name("https://evil.com/").unwrap_err();
        assert!(err.contains("not in scope"), "{err}");
        let err = s.authorize_host_name("admin.example.com").unwrap_err();
        assert!(err.contains("excluded"), "{err}");
    }

    #[test]
    fn phase_one_does_not_judge_addresses() {
        let s = vf();
        let pending = s.authorize_url_name("https://VF.com./x").unwrap();
        assert_eq!(pending.host(), "vf.com");
        assert_eq!(pending.port(), 443);

        let err = pending.clone().approve(&s, &[]).unwrap_err();
        assert!(err.contains("no resolved addresses"), "{err}");
        let err = pending
            .clone()
            .approve(&s, &ips(&["10.0.0.1"]))
            .unwrap_err();
        assert!(err.contains("10.0.0.1"), "{err}");
        let approved = pending.approve(&s, &ips(&[PUBLIC])).unwrap();
        assert_eq!(approved.ips, ips(&[PUBLIC]));

        let host = s.authorize_host_name("VF.COM.").unwrap();
        assert_eq!(host.host(), "vf.com");
        assert!(host.clone().approve(&s, &[]).is_err());
        let approved = host.approve(&s, &ips(&[PUBLIC])).unwrap();
        assert_eq!(
            (approved.host.as_str(), approved.ips),
            ("vf.com", ips(&[PUBLIC]))
        );
    }

    #[test]
    fn literal_gets_its_full_decision_in_phase_one() {
        let s = rich();
        assert!(s.authorize_url_name("http://93.184.217.1/").is_err());
        assert!(s.authorize_host_name("8.8.8.8").is_err());

        let pending = s.authorize_url_name("http://93.184.216.34:80/").unwrap();
        assert_eq!(pending.host(), "93.184.216.34");
        assert_eq!(pending.port(), 80);
        let approved = pending.approve(&s, &ips(&["10.0.0.1"])).unwrap();
        assert_eq!(approved.ips, ips(&["93.184.216.34"]));

        let pending = s.authorize_host_name("[2001:db8::1]").unwrap();
        assert_eq!(pending.host(), "2001:db8::1");
        assert_eq!(pending.approve(&s, &[]).unwrap().ips, ips(&["2001:db8::1"]));
    }

    #[test]
    fn pending_target_is_bound_to_the_scope_that_issued_it() {
        let a = scope(&["vf.com"]);
        let b = scope(&["vf.com"]);
        let pending = a.authorize_url_name("https://vf.com/").unwrap();
        let err = pending.clone().approve(&b, &ips(&[PUBLIC])).unwrap_err();
        assert!(err.contains("different scope"), "{err}");
        assert!(pending.approve(&a, &ips(&[PUBLIC])).is_ok());

        let host = a.authorize_host_name("vf.com").unwrap();
        assert!(host.approve(&b, &ips(&[PUBLIC])).is_err());

        let same = a.clone();
        let pending = a.authorize_url_name("https://vf.com/").unwrap();
        assert!(pending.approve(&same, &ips(&[PUBLIC])).is_ok());

        let reconfigured = a.clone().with_ports(&[8443]);
        let pending = a.authorize_url_name("https://vf.com/").unwrap();
        assert!(pending.approve(&reconfigured, &ips(&[PUBLIC])).is_err());
    }
}
