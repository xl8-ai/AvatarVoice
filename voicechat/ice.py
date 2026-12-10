"""ICE helpers with no heavy imports (so they can be tested without the models)."""
from __future__ import annotations

import ipaddress


def add_public_candidates(sdp: str, public_ip: str) -> str:
    """Behind a 1:1 NAT (an EC2 instance) the server only knows its private address, which a browser elsewhere cannot
    reach. With a public address, add a candidate with it for every private IPv4 UDP host candidate (the NAT keeps the
    port). Without one the SDP is returned unchanged."""
    public = (public_ip or "").strip()
    if not public:
        return sdp
    out = []
    for line in sdp.splitlines():
        out.append(line)
        parts = line.split(" ")
        # a=candidate:<foundation> <component> <proto> <priority> <ip> <port> typ host
        if _is_private_ipv4_udp_host(parts):
            pub = list(parts)
            pub[0] = "a=candidate:" + "9" + parts[0][len("a=candidate:"):]
            pub[3] = str(max(1, int(parts[3]) - 1))
            pub[4] = public
            out.append(" ".join(pub))
    return "\r\n".join(out) + "\r\n"


def _is_private_ipv4_udp_host(parts: list) -> bool:
    """a=candidate:<foundation> <component> <proto> <priority> <ip> <port> typ host: a UDP host candidate on a private IPv4 address, with a numeric priority."""
    if len(parts) < 8 or not parts[0].startswith("a=candidate:") or parts[2].lower() != "udp" or parts[6] != "typ" or parts[7] != "host":
        return False
    if not parts[3].isdigit():
        return False
    try:
        addr = ipaddress.ip_address(parts[4])
    except ValueError:
        return False
    # Loopback and link-local addresses are private too, but they are not a NAT'd host address: a public twin would point nowhere.
    return addr.version == 4 and addr.is_private and not addr.is_loopback and not addr.is_link_local and not addr.is_unspecified
