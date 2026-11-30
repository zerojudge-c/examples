#!/usr/bin/env python3
"""CARLA 0.9.16: temporary straight-line occlusion scene and RGB capture.
Run on the CARLA Windows host; leave the existing simulation tick owner running.
Only newly spawned actors are removed. No modification to ego or ROS 2.
"""
import argparse
import math
import queue
import time
from pathlib import Path

import carla


def distance(a, b):
    return math.sqrt((a.x-b.x)**2 + (a.y-b.y)**2 + (a.z-b.z)**2)


def speed(actor):
    v = actor.get_velocity()
    return 3.6 * math.sqrt(v.x*v.x + v.y*v.y + v.z*v.z)


def yaw_diff(a, b):
    return abs((a-b+180) % 360-180)


def select_ego(world, actor_id, timeout=15.0):
    # A newly connected CARLA client may not have received its actor list yet.
    # Retry without ticking/reloading the world or modifying any existing actor.
    deadline = time.monotonic() + timeout
    vehicles = []
    previous_count = None
    while True:
        vehicles = list(world.get_actors().filter('vehicle.*'))
        if len(vehicles) != previous_count:
            print(f'Actor discovery: {len(vehicles)} vehicles', flush=True)
            previous_count = len(vehicles)
        if actor_id is not None:
            matches = [a for a in vehicles if a.id == actor_id]
        else:
            matches = [a for a in vehicles if a.attributes.get('ros_name') == 'car_01']
            if not matches:
                matches = [a for a in vehicles if a.attributes.get('role_name') == 'hero']
        if len(matches) == 1:
            ego = matches[0]
            print(f'Selected ego: ID={ego.id}, role={ego.attributes.get("role_name")}, model={ego.type_id}', flush=True)
            return ego
        if len(matches) > 1:
            raise RuntimeError(f'Multiple ego candidates: {[a.id for a in matches]}. Use --ego-id ID.')
        if time.monotonic() >= deadline:
            break
        time.sleep(0.5)
    raise RuntimeError(f'Ego not found after {timeout:g}s. Requested ID={actor_id}; '
                       f'vehicles={[(a.id, a.attributes.get("role_name")) for a in vehicles]}. '
                       'Check current actor ID and keep the simulation tick owner running.')


def target_pose(wp, ego_tf, meters):
    choices = [w for w in wp.next(meters) if w.road_id == wp.road_id and
               w.lane_id == wp.lane_id and not w.is_junction]
    if len(choices) != 1:
        raise RuntimeError('No unambiguous straight driving lane ahead. Park ego on a straight road.')
    t = choices[0].transform
    origin = ego_tf.location
    fwd = ego_tf.get_forward_vector()
    dx, dy = t.location.x-origin.x, t.location.y-origin.y
    lateral = abs(-fwd.y*dx + fwd.x*dy)
    forward = dx*fwd.x + dy*fwd.y
    if lateral > 0.7 or forward <= 0 or yaw_diff(t.rotation.yaw, ego_tf.rotation.yaw) > 8:
        raise RuntimeError('Lane is curved or ego is not aligned. Park ego on a straight road.')
    return carla.Transform(t.location + carla.Location(z=0.20), t.rotation)


def spawn_test(world, pose, models, role, color):
    library = world.get_blueprint_library()
    for model in models:
        available = library.filter(model)
        if not available:
            continue
        bp = available[0]
        if bp.has_attribute('role_name'):
            bp.set_attribute('role_name', role)
        if bp.has_attribute('color'):
            bp.set_attribute('color', color)
        actor = world.try_spawn_actor(bp, pose)
        if actor is not None:
            # Apply before leaving this function; clean up even on setup failure.
            try:
                actor.set_simulate_physics(False)
            except Exception:
                actor.destroy()
                raise
            return actor
    raise RuntimeError('Spawn failed: ' + role + '. Clear traffic from the test lane and retry.')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--host', default='127.0.0.1')
    p.add_argument('--port', type=int, default=2000)
    p.add_argument('--ego-id', type=int)
    p.add_argument('--hold', type=float, default=30, help='seconds to retain the scene after capture')
    p.add_argument('--out', type=Path, default=Path('blind_zone_capture.png'))
    args = p.parse_args()
    if args.hold < 0:
        p.error('--hold must be non-negative')
    client = carla.Client(args.host, args.port)
    client.set_timeout(10.0)
    world = client.get_world()
    print(f'CARLA {args.host}:{args.port} | MAP: {world.get_map().name}', flush=True)
    ego = select_ego(world, args.ego_id)
    if speed(ego) > 0.5:
        raise RuntimeError('Stop the ego vehicle first (below 0.5 km/h).')
    if world.get_settings().no_rendering_mode:
        raise RuntimeError('RGB capture requires rendering. Enable rendering via the existing simulation setup.')
    start = ego.get_transform()
    wp = world.get_map().get_waypoint(start.location, project_to_road=True, lane_type=carla.LaneType.Driving)
    if wp is None or wp.is_junction:
        raise RuntimeError('Park ego on a straight driving lane, outside a junction.')
    blocker_pose = target_pose(wp, start, 12.0)
    target = target_pose(wp, start, 25.0)
    if distance(start.location, target.location) > 50:
        raise RuntimeError('Target is outside the 50 m test range.')
    # Refuse to introduce new vehicles into an occupied test corridor.
    fwd = start.get_forward_vector()
    for other in world.get_actors().filter('vehicle.*'):
        if other.id == ego.id:
            continue
        loc = other.get_location()
        dx, dy = loc.x-start.location.x, loc.y-start.location.y
        forward = dx*fwd.x + dy*fwd.y
        lateral = abs(-fwd.y*dx + fwd.x*dy)
        if -4 < forward < 33 and lateral < 3 and abs(loc.z-start.location.z) < 3:
            raise RuntimeError(f'Existing vehicle {other.id} occupies the test lane; clear it first.')
    actors = []
    camera = None
    spectator = world.get_spectator()
    old_view = spectator.get_transform()
    try:
        blocker = spawn_test(world, blocker_pose,
                             ['vehicle.carlamotors.carlacola', 'vehicle.mercedes.sprinter', 'vehicle.ford.ambulance', 'vehicle.volkswagen.t2'],
                             'blind_test_blocker', '80,80,80')
        actors.append(blocker)
        hidden = spawn_test(world, target,
                            ['vehicle.audi.tt', 'vehicle.tesla.model3', 'vehicle.lincoln.mkz_2020'],
                            'blind_test_target', '220,30,30')
        actors.append(hidden)
        print(f'Ego ID={ego.id}, blocker ID={blocker.id}, target ID={hidden.id}', flush=True)
        print(f'Ego to blocker: {distance(start.location, blocker.get_location()):.1f} m; '
              f'ego to target: {distance(start.location, hidden.get_location()):.1f} m', flush=True)
        print('These are scene distances, not detector results.', flush=True)
        end = hidden.get_location()
        center = carla.Location(x=(start.location.x+end.x)/2,
                                y=(start.location.y+end.y)/2,
                                z=max(start.location.z, end.z)+23)
        view = carla.Transform(center, carla.Rotation(pitch=-90, yaw=start.rotation.yaw+90))
        spectator.set_transform(view)
        bp = world.get_blueprint_library().find('sensor.camera.rgb')
        bp.set_attribute('image_size_x', '1920')
        bp.set_attribute('image_size_y', '1080')
        bp.set_attribute('fov', '90')
        bp.set_attribute('sensor_tick', '0.1')
        camera = world.spawn_actor(bp, view)
        frames = queue.Queue(maxsize=3)
        def receive(image):
            try:
                frames.put_nowait(image)
            except queue.Full:
                pass
        camera.listen(receive)
        # Do not tick the world: the existing traffic script remains the tick owner.
        # Discard initial camera images so the scene has settled.
        deadline = time.monotonic()+20
        image = None
        for _ in range(5):
            try:
                image = frames.get(timeout=max(0.1, deadline-time.monotonic()))
            except queue.Empty:
                raise RuntimeError('No RGB frames. Ensure the existing simulation/tick script is running.')
        if distance(start.location, ego.get_location()) > 0.7:
            raise RuntimeError('Ego moved during capture. Keep ego stationary and retry.')
        args.out.parent.mkdir(parents=True, exist_ok=True)
        image.save_to_disk(str(args.out.resolve()))
        print(f'CAPTURE SAVED: {args.out.resolve()} | frame={image.frame}', flush=True)
        print(f'Scene retained for {args.hold:g} seconds. Capture the real blind-zone debug output now. Ctrl+C cleans up.', flush=True)
        deadline = time.monotonic()+args.hold
        while time.monotonic() < deadline:
            if not ego.is_alive or distance(start.location, ego.get_location()) > 0.7:
                print('Ego moved; ending fixed-scene test.', flush=True)
                break
            time.sleep(0.2)
    finally:
        if camera is not None:
            try:
                camera.stop()
                camera.destroy()
            except Exception as exc:
                print('Camera cleanup error:', exc)
        for actor in reversed(actors):
            try:
                actor.destroy()
            except Exception as exc:
                print('Actor cleanup error:', exc)
        try:
            spectator.set_transform(old_view)
        except Exception as exc:
            print('Spectator restore error:', exc)
        print('Temporary scene cleanup finished (check any errors above).', flush=True)


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        print('Stopped by user.')
    except (RuntimeError, OSError) as exc:
        raise SystemExit(f'ERROR: {exc}')
