#!/usr/bin/env python3
"""Unified keyboard controller for multi-agent sim2sim/sim2real.

Publishes key commands via ZMQ so all agent processes receive them simultaneously.

Usage:
    python scripts/multi_agent_controller.py

Keys:
    i  - Init pose (all agents)
    ]  - Start policy + disable gantry (all agents)
    c  - Stop policy + re-enable gantry (all agents)
    o  - Zero actions (all agents)
    5/6/4/7/0 - kp tuning (all agents)
    r/f/w/s/a/d/q/e - skill units: lift / put down / step forward, back, left, right / turn cw, ccw
"""
import sys
sys.path.append(".")

import zmq
from utils.common import PORTS

def main():
    ctx = zmq.Context()
    pub = ctx.socket(zmq.PUB)
    pub.setsockopt(zmq.SNDHWM, 1)
    pub.setsockopt(zmq.LINGER, 0)
    pub.bind(f"tcp://*:{PORTS['control_cmd']}")

    print(f"Multi-agent controller on port {PORTS['control_cmd']}")
    print("Keys: [i] init  []] start policy  [c] stop + gantry  [o] zero  [5/6/4/7/0] kp tuning")
    print("Skills: [r] lift  [f] put down  [w/s] step forward/back  [a/d] step left/right  [q/e] turn cw/ccw")
    print("Waiting for agents to connect...")

    import time
    time.sleep(1)  # let SUB sockets connect

    from sshkeyboard import listen_keyboard

    key_pressed = set()

    def on_press(key):
        if key not in key_pressed:
            key_pressed.add(key)
            pub.send_string(key)
            print(f"  -> sent: {key!r}")

    def on_release(key):
        key_pressed.discard(key)

    listen_keyboard(on_press=on_press, on_release=on_release)


if __name__ == "__main__":
    main()
