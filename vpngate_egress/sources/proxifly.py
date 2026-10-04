"""ProxiflySource: fetch every protocol before any optional candidate cap.

The global rotating probe window bounds verification work. HTTPS-capable bare
list entries use HTTP CONNECT; explicit scheme:// entries keep their scheme.
"""
from .common import PlainListSource
BASE_URL = 'https://raw.githubusercontent.com/proxifly/free-proxy-list/main/proxies/protocols/{proto}/data.txt'
PROTOCOLS = ('http', 'https', 'socks5')

class ProxiflySource(PlainListSource):
    name = 'proxifly'
    timeout = 45.0
    urls = [("http" if p == "https" else p, BASE_URL.format(proto=p)) for p in PROTOCOLS]
