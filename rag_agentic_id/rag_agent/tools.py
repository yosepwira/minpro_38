import requests

def bmkg_latest_earthquake():
    '''Return last significant earthquake info from BMKG TEWS (if reachable).'''
    url = "https://data.bmkg.go.id/DataMKG/TEWS/autogempa.json"
    r = requests.get(url, timeout=20)
    r.raise_for_status()
    data = r.json()
    g = data.get("Infogempa", {}).get("gempa", {})
    return {
        "tanggal": g.get("Tanggal"),
        "jam": g.get("Jam"),
        "magnitude": g.get("Magnitude"),
        "kedalaman": g.get("Kedalaman"),
        "wilayah": g.get("Wilayah"),
        "dirasakan": g.get("Dirasakan"),
        "coordinates": {"lat": g.get("Lintang"), "lon": g.get("Bujur")},
        "shakemap": g.get("Shakemap")
    }

def weather_forecast(lat: float, lon: float):
    '''Simple 24h forecast using Open-Meteo (no API key).'''
    url = "https://api.open-meteo.com/v1/forecast"
    params = {"latitude": lat, "longitude": lon, "hourly": "temperature_2m", "forecast_days": 1, "timezone": "auto"}
    r = requests.get(url, params=params, timeout=20)
    r.raise_for_status()
    data = r.json()
    return {
        "location": {"lat": lat, "lon": lon},
        "hours": list(zip(data["hourly"]["time"], data["hourly"]["temperature_2m"]))
    }