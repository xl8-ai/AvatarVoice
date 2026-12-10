"""ICE helpers with no heavy imports (so they can be tested without the models)."""
from __future__ import annotations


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
        if line.startswith("a=candidate:") and len(parts) >= 8 and parts[2].lower() == "udp" and parts[6] == "typ" and parts[7] == "host" and parts[4].count(".") == 3:
            pub = list(parts)
            pub[0] = "a=candidate:" + "9" + parts[0][len("a=candidate:"):]
            pub[3] = str(max(1, int(parts[3]) - 1))
            pub[4] = public
            out.append(" ".join(pub))
    return "\r\n".join(out) + "\r\n"
