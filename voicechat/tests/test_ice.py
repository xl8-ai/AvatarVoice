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


def test_a_host_candidate_that_is_already_public_gets_no_twin():
    sdp = "\r\n".join(["v=0", "a=candidate:5 1 udp 2130706431 52.9.9.9 40003 typ host", ""])
    assert add_public_candidates(sdp, "52.1.2.3") == sdp.rstrip("\r\n") + "\r\n"
    assert "52.1.2.3" not in add_public_candidates(sdp, "52.1.2.3")


def test_every_private_range_is_twinned():
    for ip in ("10.1.2.3", "172.16.0.9", "192.168.1.5"):
        sdp = f"a=candidate:1 1 udp 2130706431 {ip} 40000 typ host\r\n"
        assert add_public_candidates(sdp, "52.1.2.3").count("52.1.2.3") == 1, ip


def test_a_malformed_candidate_line_is_left_alone_not_a_crash():
    sdp = "\r\n".join(["a=candidate:1 1 udp notanumber 10.0.0.1 40000 typ host", "a=candidate:2 1 udp 2130706431 10.0.0 40000 typ host", "a=candidate:3 1 udp", ""])
    out = add_public_candidates(sdp, "52.1.2.3")
    assert "52.1.2.3" not in out and "a=candidate:3 1 udp" in out


def test_loopback_and_link_local_host_candidates_get_no_twin():
    for ip in ("127.0.0.1", "127.8.8.8", "169.254.10.20", "0.0.0.0"):
        sdp = f"a=candidate:1 1 udp 2130706431 {ip} 40000 typ host\r\n"
        assert "52.1.2.3" not in add_public_candidates(sdp, "52.1.2.3"), ip


def test_the_twin_priority_never_drops_below_one_and_the_output_uses_crlf_whatever_the_input_used():
    sdp = "a=candidate:1 1 udp 1 10.0.3.7 40000 typ host\n"
    out = add_public_candidates(sdp, "52.1.2.3")
    twin = [l for l in out.split("\r\n") if "52.1.2.3" in l][0].split(" ")
    assert twin[3] == "1", "max(1, priority - 1), not 0"
    assert "\n" not in out.replace("\r\n", ""), "line endings are normalised to CRLF"
    assert out.endswith("\r\n")
    v6 = "a=candidate:2 1 udp 2130706431 fe80::1 40001 typ host\n"
    assert add_public_candidates(v6, "52.1.2.3") == "a=candidate:2 1 udp 2130706431 fe80::1 40001 typ host\r\n"
