import random

def get_gps_location():
    # Simulated GPS Coordinates
    lat = 28.6139 + random.uniform(-0.01, 0.01)
    lon = 77.2090 + random.uniform(-0.01, 0.01)
    return lat, lon
