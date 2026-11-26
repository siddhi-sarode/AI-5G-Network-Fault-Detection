import os
from datetime import datetime, timedelta
import numpy as np
import pandas as pd


def generate_5g_telemetry(num_samples=5000, num_towers=3):
    np.random.seed(42)
    start_time = datetime.now() - timedelta(days=7)

    data = []

    for i in range(num_samples):
        timestamp = start_time + timedelta(minutes=2 * i)
        tower_id = f"TOWER_0{np.random.randint(1, num_towers + 1)}"

        user_count = np.random.randint(10, 400)
        rsrp = np.random.uniform(-110, -70)
        sinr = np.random.uniform(0, 25)

        base_throughput = max(10, (sinr + 10) * 35 - (user_count * 0.4))
        throughput = np.clip(
            base_throughput + np.random.normal(0, 15), 10, 1000
        )

        base_latency = 8 + (user_count / 50) * 6
        latency = np.clip(base_latency + np.random.normal(0, 4), 5, 120)

        packet_loss = np.clip(np.random.exponential(scale=0.3), 0.0, 12.0)

        fault_label = 0
        rand_scenario = np.random.rand()

        if rand_scenario < 0.07:
            fault_label = 1  # Congestion
            user_count = np.random.randint(450, 750)
            latency = np.random.uniform(75, 160)
            throughput = np.random.uniform(5, 30)

        elif rand_scenario < 0.12:
            fault_label = 2  # Signal Degradation
            rsrp = np.random.uniform(-135, -112)
            sinr = np.random.uniform(-10, -1)
            throughput = np.random.uniform(2, 20)
            packet_loss = np.random.uniform(4.0, 12.0)

        elif rand_scenario < 0.15:
            fault_label = 3  # Hardware Outage
            throughput = np.random.uniform(0.1, 4.0)
            latency = np.random.uniform(180, 350)
            packet_loss = np.random.uniform(15.0, 45.0)

        data.append({
            "timestamp": timestamp.strftime("%Y-%m-%d %H:%M:%S"),
            "tower_id": tower_id,
            "rsrp_dbm": round(float(rsrp), 2),
            "sinr_db": round(float(sinr), 2),
            "latency_ms": round(float(latency), 2),
            "throughput_mbps": round(float(throughput), 2),
            "packet_loss_pct": round(float(packet_loss), 2),
            "user_count": int(user_count),
            "fault_label": int(fault_label),
        })

    df = pd.DataFrame(data)
    os.makedirs("data", exist_ok=True)
    output_path = os.path.join("data", "5g_telemetry.csv")
    df.to_csv(output_path, index=False)
    print(
        f"✓ Successfully generated {len(df)} records and saved to '{output_path}'"
    )


if __name__ == "__main__":
    generate_5g_telemetry()