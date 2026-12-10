from services.telemetry_generator import TelemetryGenerator


generator = TelemetryGenerator(seed=42)


print("=" * 70)
print("LIVE TELEMETRY GENERATOR TEST")
print("=" * 70)


for i in range(30):

    telemetry = generator.next()

    print(
        f"\nRecord {i + 1}"
    )

    print(
        f"Voltage      : {telemetry['voltage']}"
    )

    print(
        f"Current      : {telemetry['current']}"
    )

    print(
        f"Power        : {telemetry['power']}"
    )

    print(
        f"Temperature  : {telemetry['temperature']}"
    )

    print(
        f"Capacity     : {telemetry['capacity']}"
    )

    print(
        f"Health       : {telemetry['health']}"
    )

    print(
        f"Temp Rate    : {telemetry['temp_rate_of_change']}"
    )

    print(
        f"Voltage Rate : {telemetry['voltage_rate_of_change']}"
    )

    print(
        f"Cycle %      : {telemetry['cycle_percentage']}"
    )

    print(
        f"Status       : {generator.status()}"
    )


print("\n" + "=" * 70)
print("GENERATOR TEST COMPLETE")
print("=" * 70)