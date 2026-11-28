//! Deterministic scope enforcement for hosts and URLs.
//!
//! Default policy is deny. Callers resolve DNS themselves and pass the
//! addresses in, so every decision here is a pure function of its inputs.
//!
//! # Rules
//!
//! * `vf.com`: exact domain, matches only itself.
//! * `*.vf.com`: any depth of subdomain, never `vf.com` itself. At least two
//!   labels must follow the wildcard (`*.com` is rejected).
//! * `203.0.113.0/24`, `2001:db8::/32`: CIDR ranges. A bare IP is a host range.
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
//! Forbidden by default: `0.0.0.0/8`, `10.0.0.0/8`, `100.64.0.0/10`,
//! `127.0.0.0/8`, `169.254.0.0/16` (includes the cloud metadata address),
//! `172.16.0.0/12`, `192.0.0.0/24`, `192.168.0.0/16`, `198.18.0.0/15`,
//! `224.0.0.0/4`, `240.0.0.0/4`, `::/96` (unspecified, loopback, IPv4
//! compatible), `fc00::/7`, `fe80::/10`, `fec0::/10`, `ff00::/8`. IPv6
//! addresses embedding an IPv4 address (`::ffff:a.b.c.d`, `64:ff9b::/96`,
//! `2002::/16`) are also judged by the embedded IPv4 address. Only the
//! IPv4-mapped form is matched against explicit IPv4 CIDR rules.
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
//! [`Scope::check_url`] accepts only `http` and `https`, no userinfo, and a
//! port in the configured list (default 80 and 443; a missing port means the
//! scheme default). Inputs containing whitespace, control characters or
//! backslashes are rejected before parsing because parsers disagree on them.
//! The caller must connect to the host as parsed by the `url` crate, not to a
//! separately extracted string.

use std::collections::HashSet;
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr};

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

#[derive(Debug, thiserror::Error)]
pub enum ScopeError {
    #[error("invalid scope rule {rule:?}: {reason}")]
    InvalidRule { rule: String, reason: &'static str },
}

#[derive(Debug, Clone)]
pub struct Scope {
    exact: HashSet<String>,
    wildcard_suffixes: Vec<String>,
    cidrs: Vec<IpNet>,
    ports: Vec<u16>,
}

fn deny(reason: impl Into<String>) -> Decision {
    Decision::Deny(reason.into())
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

fn v4_forbidden(ip: Ipv4Addr) -> bool {
    // (network, prefix length)
    const RANGES: [(u32, u32); 11] = [
        (0x0000_0000, 8),  // 0.0.0.0/8
        (0x0A00_0000, 8),  // 10.0.0.0/8
        (0x6440_0000, 10), // 100.64.0.0/10
        (0x7F00_0000, 8),  // 127.0.0.0/8
        (0xA9FE_0000, 16), // 169.254.0.0/16
        (0xAC10_0000, 12), // 172.16.0.0/12
        (0xC000_0000, 24), // 192.0.0.0/24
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
    const RANGES: [(u128, u32); 5] = [
        (0, 96),             // ::/96
        (0xFC00 << 112, 7),  // fc00::/7
        (0xFE80 << 112, 10), // fe80::/10
        (0xFEC0 << 112, 10), // fec0::/10
        (0xFF00 << 112, 8),  // ff00::/8
    ];
    let addr = u128::from(ip);
    RANGES.iter().any(|&(net, prefix)| {
        let mask = u128::MAX << (128 - prefix);
        addr & mask == net
    })
}

fn embedded_v4(ip: Ipv6Addr) -> Option<Ipv4Addr> {
    if let Some(v4) = ip.to_ipv4_mapped() {
        return Some(v4);
    }
    let s = ip.segments();
    if s[..6] == [0x64, 0xff9b, 0, 0, 0, 0] {
        return Some(Ipv4Addr::new(
            (s[6] >> 8) as u8,
            s[6] as u8,
            (s[7] >> 8) as u8,
            s[7] as u8,
        ));
    }
    if s[0] == 0x2002 {
        return Some(Ipv4Addr::new(
            (s[1] >> 8) as u8,
            s[1] as u8,
            (s[2] >> 8) as u8,
            s[2] as u8,
        ));
    }
    None
}

fn forbidden_by_default(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(a) => v4_forbidden(a),
        IpAddr::V6(a) => v6_forbidden(a) || embedded_v4(a).is_some_and(v4_forbidden),
    }
}

impl Scope {
    pub fn new<S: AsRef<str>>(rules: &[S]) -> Result<Self, ScopeError> {
        let mut scope = Scope {
            exact: HashSet::new(),
            wildcard_suffixes: Vec::new(),
            cidrs: Vec::new(),
            ports: DEFAULT_PORTS.to_vec(),
        };
        for rule in rules {
            scope.add_rule(rule.as_ref())?;
        }
        Ok(scope)
    }

    pub fn with_ports(mut self, ports: &[u16]) -> Self {
        self.ports = ports.to_vec();
        self
    }

    fn add_rule(&mut self, rule: &str) -> Result<(), ScopeError> {
        let invalid = |reason| ScopeError::InvalidRule {
            rule: rule.to_string(),
            reason,
        };
        if rule.contains('/') {
            let net = rule.parse::<IpNet>().map_err(|_| invalid("invalid CIDR"))?;
            self.cidrs.push(net);
        } else if let Ok(ip) = rule.parse::<IpAddr>() {
            self.cidrs.push(IpNet::from(ip));
        } else if let Some(rest) = rule.strip_prefix("*.") {
            let suffix = normalize_domain(rest).map_err(invalid)?;
            if !suffix.contains('.') {
                return Err(invalid("wildcard needs at least two labels after '*.'"));
            }
            self.wildcard_suffixes.push(suffix);
        } else {
            self.exact.insert(normalize_domain(rule).map_err(invalid)?);
        }
        Ok(())
    }

    fn name_allowed(&self, name: &str) -> bool {
        self.exact.contains(name)
            || self.wildcard_suffixes.iter().any(|suffix| {
                name.len() > suffix.len() + 1
                    && name.ends_with(suffix.as_str())
                    && name.as_bytes()[name.len() - suffix.len() - 1] == b'.'
            })
    }

    fn explicitly_allows(&self, ip: IpAddr) -> bool {
        let mapped = match ip {
            IpAddr::V6(a) => a.to_ipv4_mapped().map(IpAddr::V4),
            IpAddr::V4(_) => None,
        };
        self.cidrs
            .iter()
            .any(|net| net.contains(&ip) || mapped.is_some_and(|m| net.contains(&m)))
    }

    fn check_ip_literal(&self, ip: IpAddr) -> Decision {
        if self.explicitly_allows(ip) {
            Decision::Allow
        } else if forbidden_by_default(ip) {
            deny(format!(
                "address {ip} is in a forbidden range and not explicitly allowed"
            ))
        } else {
            deny(format!("address {ip} is not in scope"))
        }
    }

    /// Checks a hostname (or IP literal) together with its resolved addresses.
    pub fn check_host(&self, host: &str, resolved_ips: &[IpAddr]) -> Decision {
        if let Some(ip) = parse_ip_literal(host) {
            return self.check_ip_literal(ip);
        }
        let name = match normalize_domain(host) {
            Ok(name) => name,
            Err(reason) => return deny(format!("invalid host: {reason}")),
        };
        if name == "localhost" || name.ends_with(".localhost") {
            return deny("localhost is never allowed");
        }
        if !self.name_allowed(&name) {
            return deny(format!("host {name} is not in scope"));
        }
        if resolved_ips.is_empty() {
            return deny(format!("host {name} has no resolved addresses"));
        }
        for &ip in resolved_ips {
            if !self.explicitly_allows(ip) && forbidden_by_default(ip) {
                return deny(format!(
                    "host {name} resolves to {ip}, a forbidden range not explicitly allowed"
                ));
            }
        }
        Decision::Allow
    }

    pub fn check_url(&self, url: &str, resolved_ips: &[IpAddr]) -> Decision {
        if url
            .chars()
            .any(|c| c.is_control() || c.is_whitespace() || c == '\\')
        {
            return deny("url contains control, whitespace or backslash characters");
        }
        let parsed = match Url::parse(url) {
            Ok(parsed) => parsed,
            Err(e) => return deny(format!("unparsable url: {e}")),
        };
        if !matches!(parsed.scheme(), "http" | "https") {
            return deny(format!("scheme {} is not allowed", parsed.scheme()));
        }
        let after_scheme = url.split_once(':').map_or("", |(_, rest)| rest);
        let authority = after_scheme
            .trim_start_matches('/')
            .split(['/', '?', '#'])
            .next()
            .unwrap_or("");
        if authority.contains('@') || !parsed.username().is_empty() || parsed.password().is_some() {
            return deny("userinfo in url is not allowed");
        }
        match parsed.port_or_known_default() {
            Some(port) if self.ports.contains(&port) => {}
            Some(port) => return deny(format!("port {port} is not allowed")),
            None => return deny("url has no usable port"),
        }
        match parsed.host() {
            Some(Host::Domain(domain)) => self.check_host(domain, resolved_ips),
            Some(Host::Ipv4(ip)) => self.check_ip_literal(IpAddr::V4(ip)),
            Some(Host::Ipv6(ip)) => self.check_ip_literal(IpAddr::V6(ip)),
            None => deny("url has no host"),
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
}
