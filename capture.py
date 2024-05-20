import pyshark
import os
import threading
import csv
import time
from datetime import datetime

# Global variable for the update interval
UPDATE_INTERVAL = 5

stop_sniffing = threading.Event()
packet_data = []
output_file = 'packet_data.csv'


def capture_packets(network_interface):
    global packet_data
    capture = pyshark.LiveCapture(interface=network_interface)
    print(f"Capturing packets on interface {network_interface}. Press Enter to stop...")

    def sniff_packets():
        try:
            for packet in capture.sniff_continuously():
                if stop_sniffing.is_set():
                    break
                try:
                    timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
                    src_ip = packet.ip.src
                    dst_ip = packet.ip.dst
                    protocol = packet.highest_layer
                    length = packet.length

                    packet_info = (timestamp, src_ip, dst_ip, protocol, length)
                    print(f"Packet: {timestamp}, {src_ip} -> {dst_ip}, Protocol: {protocol}, Length: {length}")

                    packet_data.append(packet_info)
                except AttributeError:
                    # Skip packets that don't have IP layer
                    continue
                except Exception as e:
                    print(f"An error occurred while processing packet: {e}")
        except Exception as e:
            print(f"An error occurred during capture: {e}")

    # Start the sniffing in a separate thread
    sniff_thread = threading.Thread(target=sniff_packets)
    sniff_thread.start()

    # Start the saving thread
    save_thread = threading.Thread(target=periodic_save)
    save_thread.start()

    # Wait for the user to press Enter to stop the sniffing
    input()
    stop_sniffing.set()
    sniff_thread.join()
    save_thread.join()
    print("Stopped packet capture.")


def save_packets_to_csv(packet_data, output_file):
    print("Time to save the packets")

    if packet_data:
        # Debugging output for packet data
        print(f"Captured {len(packet_data)} packets.")
        print(f"Saving packet data to {output_file}")
        try:
            with open(output_file, mode='w', newline='') as file:
                writer = csv.writer(file)
                writer.writerow(['Timestamp', 'SourceIP', 'DestinationIP', 'Protocol', 'Length'])  # CSV header
                writer.writerows(packet_data)
            print(f"File saved to {output_file}")
        except Exception as e:
            print(f"An error occurred while saving the file: {e}")
    else:
        print("No packet data captured.")


def periodic_save():
    while not stop_sniffing.is_set():
        time.sleep(UPDATE_INTERVAL)
        save_packets_to_csv(packet_data, output_file)


if __name__ == "__main__":
    # Specify the network interface to capture packets (use 'Wi-Fi' or 'Ethernet' interface)
    interface = "Wi-Fi"  # Update this with your actual interface name
    print(f"Output file path: {output_file}")
    capture_packets(interface)
    print(packet_data)
