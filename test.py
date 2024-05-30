import pyshark

for interface in pyshark.LiveCapture().interfaces:
    print(interface)
