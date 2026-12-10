from voicechat.ice import add_public_candidates

PRIVATE = "a=candidate:1 1 udp 2130706431 10.0.3.7 40000 typ host"
SDP = "\r\n".join(["v=0", "m=audio 9 UDP/TLS/RTP/SAVPF 111", PRIVATE, "a=candidate:2 1 udp 2130706431 fe80::1 40001 typ host", "a=candidate:3 1 tcp 1000 10.0.3.7 9 typ host", "a=candidate:4 1 udp 1694498815 3.4.5.6 40002 typ srflx raddr 0.0.0.0 rport 0", ""])


def lines(sdp):
    return sdp.split("\r\n")


def test_without_a_public_address_the_sdp_is_unchanged():
    assert add_public_candidates(SDP, "") == SDP
    assert add_public_candidates(SDP, "   ") == SDP


def test_a_private_ipv4_udp_host_candidate_gets_a_public_twin_with_the_same_port():
    out = lines(add_public_candidates(SDP, "52.1.2.3"))
    i = out.index(PRIVATE)
    twin = out[i + 1].split(" ")
    assert twin[4] == "52.1.2.3" and twin[5] == "40000" and twin[0] == "a=candidate:91"
    assert int(twin[3]) < 2130706431, "ranked just below the private one"
    assert out.count(PRIVATE) == 1


def test_other_candidates_get_no_twin():
    out = add_public_candidates(SDP, "52.1.2.3")
    assert out.count("52.1.2.3") == 1                 # only the one IPv4 UDP host candidate
    assert "a=candidate:92" not in out and "a=candidate:93" not in out and "a=candidate:94" not in out
    assert out.endswith("\r\n")
