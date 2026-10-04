# Checked-source inputs in egress v5

Research checked September 10, 2026. These are **publisher claims**, not certification from this machine or from your Docker host. Adapters retrieve data only; they never execute upstream scripts. Repositories and their underlying candidate inventories are not necessarily independent.

| Adapter name | Publisher and selected data | Scheduling evidence and limitations |
|---|---|---|
| `proxmint` | [Proxmint/free-proxy-list](https://github.com/proxmint/free-proxy-list), `proxies/all.json` | Publisher documents half-hourly HTTPS echo testing and latency/uptime/score metadata. It explicitly derives candidates from monosans, GeoNode, TheSpeedX and Proxifly. Useful as a quality signal, not proof of additional unique endpoints. |
| `naravid19` | [naravid19/checked-proxies](https://github.com/naravid19/checked-proxies), `proxies_pretty.json` | Publisher describes hourly checks. JSON declares protocol, host, port and a seconds-valued timeout. Upstream exit/geolocation fields are **not** imported as verification evidence. |
| `thordata` | [Thordata/awesome-free-proxy-list](https://github.com/Thordata/awesome-free-proxy-list), `proxies/json/all.json` | Publisher exposes verification results, latency and survival streaks. The adapter retains these ordering hints instead of fetching overlapping stable/fast/trusted subsets separately. |
| `kangproxy-tested` | [officialputuid/KangProxy](https://github.com/officialputuid/KangProxy), `xResults/RAW.txt` | Uses the explicitly labelled TESTED subset, not the broad ALL list. No per-row timestamp is assumed. |
| `vann-checked` | [Vann-Dev/proxy-list](https://github.com/Vann-Dev/proxy-list), `proxies/https-tested/google.txt` and `microsoft.txt` | HTTPS-destination-tested HTTP proxy lists. Reaching these sites is not evidence of Gemini API country/account eligibility. |
| `elliott-checked` | [elliottophellia/proxylist](https://github.com/elliottophellia/proxylist), `results/pmix_checked.txt`, branch `master` | Publisher calls this an hourly checked mixed-protocol list. Only supported protocols and literal public addresses survive parsing; private/shared ranges are rejected. |

## Attribution

Proxy data from [Proxmint's Free Proxy List](https://proxmint.com/free-proxies) ([source](https://github.com/proxmint/free-proxy-list)), licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). This integration normalizes metadata and uses it as scheduling hints. No proxy-list snapshot is redistributed in this patch. The other publishers are credited above; consult each repository's applicable terms before redistributing its data.

## Exact data URLs

```text
https://raw.githubusercontent.com/proxmint/free-proxy-list/main/proxies/all.json
https://raw.githubusercontent.com/naravid19/checked-proxies/main/proxies_pretty.json
https://raw.githubusercontent.com/Thordata/awesome-free-proxy-list/main/proxies/json/all.json
https://raw.githubusercontent.com/officialputuid/KangProxy/main/xResults/RAW.txt
https://raw.githubusercontent.com/Vann-Dev/proxy-list/main/proxies/https-tested/google.txt
https://raw.githubusercontent.com/Vann-Dev/proxy-list/main/proxies/https-tested/microsoft.txt
https://raw.githubusercontent.com/elliottophellia/proxylist/master/results/pmix_checked.txt
```

Public repositories were read through web research. Fetching these feeds from the execution container was unavailable due to DNS, so adapter tests use HTTPX mock responses shaped like the retrieved data. No endpoint in these lists has been tested through a real public proxy here. Run the source diagnostic inside your own controller container to verify retrieval and parsing there.

## Data handling

The default raw registry expands from 22 to **28** source adapters. Six new adapters use seven data files; these are not seven independent exit networks. The existing three sing-box feeds are retained. `EGRESS_RAW_SOURCES` is an optional comma-separated allowlist; `EGRESS_DISABLED_SOURCES` subtracts adapters from the raw registry. Empty values use defaults. Neither setting changes the sing-box feeds.

Explicit JSON `http`, `https` and `socks5` transport schemes are preserved. HTTP CONNECT and TLS-to-proxy are not treated as the same transport. The Vann bare-address lists are declared as HTTP CONNECT candidates. SOCKS4, authenticated rows, malformed ports, nonliteral addresses and nonpublic addresses are rejected by the new adapters. Country, reported exit IP and publisher validation times never become local admission evidence. Invalid numeric scores are ignored. Explicitly old/future publisher timestamps lose their checked-priority bonus; missing timestamps are not invented.

Existing source adapters retain their own parsing rules. These additions do not constitute an audit of every upstream publisher or every existing parser.

Public proxy operators remain untrusted. A publisher's checked/elite label means a particular check passed, not that the endpoint is private, safe for sensitive traffic, stable, or authorized to serve all destinations. Proxmint and KangProxy explicitly warn against sensitive traffic. End-to-end TLS remains required, but does not make an unknown proxy operator trusted.
