# VPNGate egress worker: single OpenVPN tunnel + tinyproxy HTTP CONNECT proxy.
# Reference implementation modeled on TinyActive/AutoGate's slave containers.
#
# Each worker exposes an HTTP proxy on :8080. Outbound traffic is bound (via
# tinyproxy's Bind directive) to the OpenVPN tun0 interface, so all requests made
# through the proxy exit via that specific VPNGate server's public IP.
FROM alpine:3.20

RUN apk --no-cache add openvpn tinyproxy bash iproute2 curl

COPY run.sh /run.sh
COPY tinyproxy.conf /etc/tinyproxy/tinyproxy.conf

EXPOSE 8080

CMD ["/bin/sh", "/run.sh"]
