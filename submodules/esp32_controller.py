#!/usr/bin/env python3
"""
ESP32 Relay Controller – maps voice commands to ESP32 HTTP endpoints.
"""

import requests

# ==================== CONFIGURATION ====================
#ESP32_BASE_URL = "http://10.57.149.50"
ESP32_BASE_URL = "http://10.198.21.190"

# Command mapping: phrase (lowercase) -> (list of endpoints, response text)
# Endpoints defined in the ESP32 Arduino code:
#   /tubeon, /tubeoff   (pin 14)
#   /cupon, /cupoff     (pin 27)
#   /f1on, /f1off       (pin 26)
#   /f2on, /f2off       (pin 25)
#   /f3on, /f3off       (pin 33)
#   /hoon, /hooff       (pin 32 – cupboard lights)
#   /l2on, /l2off       (pin 12 – hologram fan)
# =======================================================

COMMAND_MAP = {
    # --- Lights ---
    "turn on the lights":           (["/tubeon", "/cupon"], "All lights turned ON."),
    "turn off the lights":          (["/tubeoff", "/cupoff"], "All lights turned OFF."),
    "turn on left panel lights":    (["/tubeon"], "Left panel lights ON."),
    "turn off left panel lights":   (["/tubeoff"], "Left panel lights OFF."),
    "turn on right panel lights":   (["/cupon"], "Right panel lights ON."),
    "turn off right panel lights":  (["/cupoff"], "Right panel lights OFF."),
    "turn on middle panel lights":  (["/cupon"], "Middle panel lights ON."),  # same as right
    "turn off middle panel lights": (["/cupoff"], "Middle panel lights OFF."),

    # --- Fans ---
    "turn on the fan":              (["/f1on", "/f2on", "/f3on"], "All fans turned ON."),
    "turn off the fan":             (["/f1off", "/f2off", "/f3off"], "All fans turned OFF."),
    "turn on all fans":             (["/f1on", "/f2on", "/f3on"], "All fans turned ON."),
    "turn off all fans":            (["/f1off", "/f2off", "/f3off"], "All fans turned OFF."),
    "turn on left panel fan":       (["/f2on"], "Left panel fan ON."),
    "turn off left panel fan":      (["/f2off"], "Left panel fan OFF."),
    "turn on middle panel fan":     (["/f3on"], "Middle panel fan ON."),
    "turn off middle panel fan":    (["/f3off"], "Middle panel fan OFF."),

    # --- Cupboard lights (pin 32) ---
    "turn on cupboard lights":      (["/hoon"], "Cupboard lights ON."),
    "turn off cupboard lights":     (["/hooff"], "Cupboard lights OFF."),
    "turn on the cupboard":         (["/hoon"], "Cupboard lights ON."),
    "turn off the cupboard":        (["/hooff"], "Cupboard lights OFF."),

    # --- Hologram fan (pin 12) ---
    "turn on hologram":             (["/l2on"], "Hologram fan ON."),
    "turn off hologram":            (["/l2off"], "Hologram fan OFF."),
    "turn on the hologram":         (["/l2on"], "Hologram fan ON."),
    "turn off the hologram":        (["/l2off"], "Hologram fan OFF."),
}


class ESP32Controller:
    def __init__(self, base_url=ESP32_BASE_URL):
        self.base_url = base_url.rstrip('/')

    def send_request(self, endpoint):
        """Send GET request to the ESP32 endpoint. Returns True if OK."""
        url = f"{self.base_url}{endpoint}"
        try:
            resp = requests.get(url, timeout=3)
            return resp.status_code == 200
        except requests.RequestException:
            return False

    def execute(self, voice_text: str) -> str | None:
        """
        Check if voice_text matches a known command.
        If yes, perform the action and return a description.
        Otherwise return None (so the LLM can handle it).
        """
        text = voice_text.strip().lower()
        # Try exact phrase first, then simple keyword matching
        for phrase, (endpoints, success_msg) in COMMAND_MAP.items():
            if phrase in text:
                # Send all required requests
                all_ok = all(self.send_request(ep) for ep in endpoints)
                if all_ok:
                    return success_msg
                else:
                    return f"Error: Could not reach ESP32 for '{success_msg}'."
        return None  # no match


# Quick test if run directly
if __name__ == "__main__":
    controller = ESP32Controller()
    test_text = input("Test command: ")
    result = controller.execute(test_text)
    print(result if result else "No match.")
