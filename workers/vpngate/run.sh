#!/bin/sh
# VPNGate egress worker supervisor.
#
# Starts the OpenVPN tunnel bound to the per-worker assignment, then runs tinyproxy so
# all outbound traffic from :8080 egresses via the tunnel. tinyproxy's `Bind` is set to
# the tunnel's tun0 address so the exit IP is the relay's, not the container's NAT.
#
# VPNGate relays cycle their sessions and can hand the tunnel a NEW tun0 IP on reconnect.
# tinyproxy's Bind is tied to the source IP, so we must re-bind tinyproxy whenever the
# tun0 address changes -- otherwise egress silently dies (the classic 'Bound to <old IP>'
# failure). This supervisor watches tun0 and restarts tinyproxy on any IP change.
set -e

if [ ! -f /config/worker.ovpn ]; then
    echo "ERROR: /config/worker.ovpn not found" >&2
    exit 1
fi

openvpn \
    --config /config/worker.ovpn \
    --auth-nocache \
    --script-security 2 \
    --daemon

get_addr() {
    ip -4 -o addr show dev "$1" 2>/dev/null | awk '{print $4}' | cut -d/ -f1
}

# Wait for tun0 to come up (VPN client handshake + address assignment).
tun_addr=""
for i in $(seq 1 90); do
    tun_addr="$(get_addr tun0)"
    [ -n "$tun_addr" ] && break
    sleep 1
done

if [ -z "$tun_addr" ]; then
    echo "ERROR: tun0 never came up; OpenVPN failed to connect" >&2
    exit 1
fi

eth_addr="$(get_addr eth0)"
if [ -z "$eth_addr" ]; then
    echo "ERROR: eth0 has no IPv4 address" >&2
    exit 1
fi

echo "tun0=$tun_addr eth0=$eth_addr"

start_tinyproxy() {
    # tinyproxy's Listen = where connections are accepted (eth0).
    # tinyproxy's Bind  = the source address used for outbound connections (tun0).
    sed -i "s/^Listen .*/Listen $eth_addr/" /etc/tinyproxy/tinyproxy.conf
    sed -i "s/^Bind .*/Bind $tun_addr/" /etc/tinyproxy/tinyproxy.conf
    # Kill any prior instance before starting a fresh one bound to the new IP.
    pkill -x tinyproxy 2>/dev/null || true
    sleep 0.5
    tinyproxy -d -c /etc/tinyproxy/tinyproxy.conf &
    echo "tinyproxy bound to $tun_addr (pid $!)"
}

start_tinyproxy

# Watch tun0: if the assigned address changes (tunnel reconnected), re-bind tinyproxy to
# the new source IP so egress keeps flowing through the relay.
while true; do
    new="$(get_addr tun0)"
    if [ -n "$new" ] && [ "$new" != "$tun_addr" ]; then
        echo "tun0 changed: $tun_addr -> $new; re-binding tinyproxy"
        tun_addr="$new"
        start_tinyproxy
    fi
    sleep 5
done
