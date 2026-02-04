from cryptography.fernet import Fernet
from gps_module import get_gps_location
import datetime

# Generate key first time and store safely
key = Fernet.generate_key()
cipher = Fernet(key)

def send_alert(person_name):
    lat, lon = get_gps_location()

    alert_message = f"""
    ALERT: Unauthorized Person Detected
    Person: {person_name}
    Location: {lat}, {lon}
    Time: {datetime.datetime.now()}
    """

    encrypted = cipher.encrypt(alert_message.encode())

    print("\n🔴 ALERT SENT (Encrypted):")
    print(encrypted)
