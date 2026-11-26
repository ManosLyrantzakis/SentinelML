"""Feature definitions shared by the API, training, and evaluation code.

The categorical vocabularies are every value that appears in the UNSW-NB15
training and testing CSV files. Values outside them are rejected by the API,
because the one-hot encoder would silently ignore them.
"""

CATEGORICAL_FEATURES = ["proto", "service", "state"]

NUMERICAL_FEATURES = [
    "dur", "spkts", "dpkts", "sbytes", "dbytes", "rate", "sttl", "dttl",
    "sload", "dload", "sloss", "dloss", "sinpkt", "dinpkt", "sjit", "djit",
    "swin", "stcpb", "dtcpb", "dwin", "tcprtt", "synack", "ackdat", "smean",
    "dmean", "trans_depth", "response_body_len", "ct_srv_src", "ct_state_ttl",
    "ct_dst_ltm", "ct_src_dport_ltm", "ct_dst_sport_ltm", "ct_dst_src_ltm",
    "is_ftp_login", "ct_ftp_cmd", "ct_flw_http_mthd", "ct_src_ltm",
    "ct_srv_dst", "is_sm_ips_ports",
]

# Column order the saved model pipeline was trained with.
FEATURE_COLUMNS = [
    "dur", "proto", "service", "state",
    *NUMERICAL_FEATURES[1:],
]

TARGET_COLUMN = "label"
DROP_COLUMNS = ["id", "attack_cat", "label"]

SERVICES = frozenset({
    "-", "dhcp", "dns", "ftp", "ftp-data", "http", "irc", "pop3", "radius",
    "smtp", "snmp", "ssh", "ssl",
})

STATES = frozenset({
    "ACC", "CLO", "CON", "ECO", "FIN", "INT", "PAR", "REQ", "RST", "URN", "no",
})

PROTOCOLS = frozenset({
    "3pc", "a/n", "aes-sp3-d", "any", "argus", "aris", "arp", "ax.25",
    "bbn-rcc", "bna", "br-sat-mon", "cbt", "cftp", "chaos", "compaq-peer",
    "cphb", "cpnx", "crtp", "crudp", "dcn", "ddp", "ddx", "dgp", "egp",
    "eigrp", "emcon", "encap", "etherip", "fc", "fire", "ggp", "gmtp", "gre",
    "hmp", "i-nlsp", "iatp", "ib", "icmp", "idpr", "idpr-cmtp", "idrp",
    "ifmp", "igmp", "igp", "il", "ip", "ipcomp", "ipcv", "ipip", "iplt",
    "ipnip", "ippc", "ipv6", "ipv6-frag", "ipv6-no", "ipv6-opts",
    "ipv6-route", "ipx-n-ip", "irtp", "isis", "iso-ip", "iso-tp4",
    "kryptolan", "l2tp", "larp", "leaf-1", "leaf-2", "merit-inp", "mfe-nsp",
    "mhrp", "micp", "mobile", "mtp", "mux", "narp", "netblt", "nsfnet-igp",
    "nvp", "ospf", "pgm", "pim", "pipe", "pnni", "pri-enc", "prm", "ptp",
    "pup", "pvp", "qnx", "rdp", "rsvp", "rtp", "rvd", "sat-expak", "sat-mon",
    "sccopmce", "scps", "sctp", "sdrp", "secure-vmtp", "sep", "skip", "sm",
    "smp", "snp", "sprite-rpc", "sps", "srp", "st2", "stp", "sun-nd",
    "swipe", "tcf", "tcp", "tlsp", "tp++", "trunk-1", "trunk-2", "ttp",
    "udp", "unas", "uti", "vines", "visa", "vmtp", "vrrp", "wb-expak",
    "wb-mon", "wsn", "xnet", "xns-idp", "xtp", "zero",
})
