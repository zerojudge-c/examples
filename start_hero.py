"""Create (or reuse) a CARLA ego vehicle with role_name='hero'.

Run while the CARLA server is open. Keep this script running while
blind_zone_lidar_v2.py uses the ego vehicle.
"""

import random
import time

import carla

HOST = "127.0.0.1"
PORT = 2000
MODEL = "vehicle.tesla.model3"


def main():
    client = carla.Client(HOST, PORT)
    client.set_timeout(30.0)
    world = client.get_world()

    heroes = [
        vehicle
        for vehicle in world.get_actors().filter("vehicle.*")
        if vehicle.attributes.get("role_name") == "hero"
    ]

    created_here = False
    if heroes:
        ego = heroes[0]
        print(f"Found existing hero vehicle: id={ego.id}")
    else:
        blueprint = world.get_blueprint_library().find(MODEL)
        blueprint.set_attribute("role_name", "hero")

        spawn_points = list(world.get_map().get_spawn_points())
        random.shuffle(spawn_points)

        ego = None
        for spawn_point in spawn_points:
            ego = world.try_spawn_actor(blueprint, spawn_point)
            if ego is not None:
                break

        if ego is None:
            raise RuntimeError("No free vehicle spawn point found")

        created_here = True
        ego.set_autopilot(True)
        print("Hero vehicle created successfully!")

    print(f"Ego ID: {ego.id}")
    print(f"Model: {ego.type_id}")
    print(f"Role: {ego.attributes.get('role_name')}")
    print("Keep this terminal open. Press Ctrl+C to stop.")

    try:
        while ego.is_alive:
            time.sleep(1)
    except KeyboardInterrupt:
        pass
    finally:
        if created_here and ego.is_alive:
            ego.destroy()
            print("Cleaned up hero vehicle created by this script.")


if __name__ == "__main__":
    main()
