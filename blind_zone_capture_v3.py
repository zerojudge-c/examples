#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Standalone CARLA 0.9.16 geometry test. Spawns three temporary vehicles.
Does not move the existing hero, change world settings, or tick the world.
Keep the existing simulation tick owner running. Run in a test simulation only.
"""
import argparse
import math
import queue
import time
from pathlib import Path
import carla

MAX_DISTANCE = 50.0
OCCLUSION_THRESHOLD = 0.60
MIN_DISTANCE_GAP = 2.0
# Geometry functions copied unchanged from archived blind_zone_lidar_v2.py.

def wrap_angle(angle):
    """
    限制在 [-pi, pi]
    """

    return math.atan2(
        math.sin(angle),
        math.cos(angle)
    )

def angle_diff(a, b):
    """
    最短角度差
    """

    return wrap_angle(a - b)

def world_to_ego(point, ego_transform):
    """
    CARLA World coordinate
            ↓
        Ego coordinate

    Ego coordinate:

            +X
         Forward
            ↑
            │
      -Y ← Ego → +Y

    """

    ego_location = ego_transform.location

    dx = point.x - ego_location.x
    dy = point.y - ego_location.y

    yaw = math.radians(
        ego_transform.rotation.yaw
    )

    cos_yaw = math.cos(yaw)
    sin_yaw = math.sin(yaw)

    x_local = (
        cos_yaw * dx
        + sin_yaw * dy
    )

    y_local = (
        -sin_yaw * dx
        + cos_yaw * dy
    )

    return x_local, y_local

def get_vehicle_projection(actor, ego_transform):
    """
    計算一台車在 Ego 看出去的：

        distance
        center angle
        angular half width

    angular half width 是利用 CARLA Bounding Box
    的 8 個角計算。
    """

    try:

        location = actor.get_location()

        x, y = world_to_ego(
            location,
            ego_transform
        )

        distance = math.hypot(x, y)

        if distance < 0.5:
            return None

        center_angle = math.atan2(
            y,
            x
        )

        bbox = actor.bounding_box

        vertices = bbox.get_world_vertices(
            actor.get_transform()
        )

        angular_offsets = []

        for vertex in vertices:

            vx, vy = world_to_ego(
                vertex,
                ego_transform
            )

            if math.hypot(vx, vy) < 0.1:
                continue

            corner_angle = math.atan2(
                vy,
                vx
            )

            offset = angle_diff(
                corner_angle,
                center_angle
            )

            angular_offsets.append(
                abs(offset)
            )

        if not angular_offsets:
            return None

        half_width = max(
            angular_offsets
        )

        # 用 bbox 平面尺寸估計車子的半徑
        radius = math.hypot(
            bbox.extent.x,
            bbox.extent.y
        )

        return {
            "actor": actor,
            "id": actor.id,
            "type": actor.type_id,

            "location": location,

            "x": x,
            "y": y,

            "distance": distance,

            "angle": center_angle,
            "half_width": half_width,

            "radius": radius
        }

    except RuntimeError:
        # Actor 剛好被 CARLA 刪掉
        return None

def angular_overlap_ratio(target, blocker):
    """
    計算 blocker 遮住 target 的角度比例。

    target:

         |-------------|

    blocker:

             |------|

    overlap ratio:

          overlap
        -------------
        target width
    """

    target_half = target["half_width"]
    blocker_half = blocker["half_width"]

    relative_angle = angle_diff(
        blocker["angle"],
        target["angle"]
    )

    # target 以自己中心角為 0
    target_left = -target_half
    target_right = target_half

    blocker_left = (
        relative_angle
        - blocker_half
    )

    blocker_right = (
        relative_angle
        + blocker_half
    )

    overlap_left = max(
        target_left,
        blocker_left
    )

    overlap_right = min(
        target_right,
        blocker_right
    )

    overlap = max(
        0.0,
        overlap_right - overlap_left
    )

    target_width = (
        2.0 * target_half
    )

    if target_width < 1e-6:
        return 0.0

    return overlap / target_width

def detect_blind_vehicles(projections):

    results = []

    for target in projections:

        best_blocker = None
        best_overlap = 0.0

        for blocker in projections:

            if target["id"] == blocker["id"]:
                continue

            # blocker 必須比 target 靠近 Ego
            if blocker["distance"] >= (
                target["distance"]
                - MIN_DISTANCE_GAP
            ):
                continue

            overlap = angular_overlap_ratio(
                target,
                blocker
            )

            if overlap > best_overlap:

                best_overlap = overlap
                best_blocker = blocker

        if (
            best_blocker is not None
            and
            best_overlap >= OCCLUSION_THRESHOLD
        ):

            results.append({
                "target": target,
                "blocker": best_blocker,
                "overlap": best_overlap
            })

    return results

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




def candidates(world):
    # Evaluate actual waypoint geometry, not road IDs (which can change on a straight road).
    occupied = [a.get_location() for a in world.get_actors()
                if a.type_id.startswith(('vehicle.', 'walker.'))]
    found = []
    for wp in world.get_map().generate_waypoints(5.0):
        if wp.is_junction or wp.lane_type != carla.LaneType.Driving:
            continue
        origin = wp.transform
        yaw = math.radians(origin.rotation.yaw)
        c, s = math.cos(yaw), math.sin(yaw)
        poses = [origin]
        for d in (4., 8., 12., 16., 20., 25., 30.):
            valid = []
            for nxt in wp.next(d):
                tf = nxt.transform
                dx, dy = tf.location.x-origin.location.x, tf.location.y-origin.location.y
                forward, lateral = c*dx+s*dy, -s*dx+c*dy
                angle = abs((tf.rotation.yaw-origin.rotation.yaw+180)%360-180)
                if (not nxt.is_junction and nxt.lane_type == carla.LaneType.Driving
                    and abs(forward-d) < 1.5 and abs(lateral) < 0.65 and angle < 7
                    and abs(tf.location.z-origin.location.z) < 1.5):
                    valid.append(tf)
            if len(valid) != 1:
                break
            poses.append(valid[0])
        if len(poses) != 8:
            continue
        # Reject occupied corridor including a buffer around both ends.
        clearance = 1000.0
        for loc in occupied:
            if abs(loc.z-origin.location.z) > 4:
                continue
            dx, dy = loc.x-origin.location.x, loc.y-origin.location.y
            f, l = c*dx+s*dy, -s*dx+c*dy
            gap = math.hypot(f-min(30., max(0., f)), l)
            clearance = min(clearance, gap)
        if clearance < 8.0:
            continue
        found.append((clearance, [carla.Transform(poses[i].location+carla.Location(z=0.20), poses[i].rotation) for i in (0,3,6)]))
    found.sort(key=lambda v: v[0], reverse=True)
    return found


def cleanup(actors):
    for actor in reversed(actors):
        try:
            if actor.is_alive:
                actor.destroy()
        except Exception as exc:
            print('Cleanup error:', exc, flush=True)


def test_geometry(world, ego, blocker, target):
    tf = ego.get_transform()
    projections = []
    for actor in world.get_actors().filter('vehicle.*'):
        if actor.id == ego.id:
            continue
        p = get_vehicle_projection(actor, tf)
        if p is not None and p['distance'] <= MAX_DISTANCE:
            projections.append(p)
    p = next((p for p in projections if p['id'] == target.id), None)
    b = next((p for p in projections if p['id'] == blocker.id), None)
    if p is None or b is None:
        return None
    hit = next((r for r in detect_blind_vehicles(projections) if r['target']['id'] == target.id), None)
    return p, b, hit


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--host', default='127.0.0.1')
    ap.add_argument('--port', type=int, default=2000)
    ap.add_argument('--hold', type=float, default=30.)
    ap.add_argument('--out', type=Path, default=Path('blind_zone_capture_v3.png'))
    args = ap.parse_args()
    if args.hold < 0:
        ap.error('--hold must be non-negative')
    client = carla.Client(args.host,args.port)
    client.set_timeout(10.)
    world = client.get_world()
    print('MAP:', world.get_map().name, flush=True)
    if world.get_settings().no_rendering_mode:
        raise RuntimeError('RGB camera needs rendering enabled.')
    # Wait for initial world actor discovery before choosing a road.
    time.sleep(2.)
    print('Existing vehicles:', len(world.get_actors().filter('vehicle.*')), flush=True)
    print('Searching map for a free straight lane...', flush=True)
    choices = candidates(world)
    print('Candidate lanes:', len(choices), flush=True)
    if not choices:
        raise RuntimeError('No free straight lane found. Reduce NPC traffic and rerun.')
    actors = []
    camera = None
    spectator = world.get_spectator()
    old_view = spectator.get_transform()
    try:
        for _, poses in choices[:30]:
            try:
                actors.append(spawn_test(world, poses[0], ['vehicle.tesla.model3'], 'blind_test_ego', '0,100,220'))
                actors.append(spawn_test(world, poses[1], ['vehicle.mercedes.sprinter','vehicle.carlamotors.firetruck','vehicle.carlamotors.carlacola'], 'blind_test_blocker', '80,80,80'))
                actors.append(spawn_test(world, poses[2], ['vehicle.audi.tt','vehicle.tesla.model3'], 'blind_test_target', '220,30,30'))
                break
            except RuntimeError as exc:
                print('Candidate spawn failed, trying another lane:', exc, flush=True)
                cleanup(actors)
                actors.clear()
        if len(actors) != 3:
            raise RuntimeError('Could not spawn all three test vehicles. Reduce NPC traffic and retry.')
        ego, blocker, target = actors
        print(f'TEST ACTORS: ego={ego.id}, blocker={blocker.id}, target={target.id}', flush=True)
        print('Existing hero has not been moved.', flush=True)
        start, end = ego.get_transform(), target.get_location()
        view = carla.Transform(carla.Location(x=(start.location.x+end.x)/2, y=(start.location.y+end.y)/2, z=max(start.location.z,end.z)+23), carla.Rotation(pitch=-90, yaw=start.rotation.yaw+90))
        spectator.set_transform(view)
        bp = world.get_blueprint_library().find('sensor.camera.rgb')
        for key,value in [('image_size_x','1920'),('image_size_y','1080'),('fov','90'),('sensor_tick','0.1')]:
            bp.set_attribute(key,value)
        camera = world.spawn_actor(bp,view)
        frames = queue.Queue(maxsize=3)
        def receive(image):
            try:
                frames.put_nowait(image)
            except queue.Full:
                pass
        camera.listen(receive)
        deadline = time.monotonic()+25
        for _ in range(5):
            try:
                image = frames.get(timeout=max(.1,deadline-time.monotonic()))
            except queue.Empty:
                raise RuntimeError('No RGB frames. Keep the existing simulation tick owner running.')
        args.out.parent.mkdir(parents=True,exist_ok=True)
        image.save_to_disk(str(args.out.resolve()))
        print('CAPTURE SAVED:',args.out.resolve(), '| camera frame=',image.frame, flush=True)
        # Evaluate live actor geometry separately from RGB (not frame synchronized).
        result = test_geometry(world,ego,blocker,target)
        lines = ['Geometry test using archived blind_zone_lidar_v2.py functions (not ROS 2 or LiDAR-only).', f'ego={ego.id}, blocker={blocker.id}, target={target.id}', 'Camera and geometry are sampled separately.']
        if result is None:
            lines.append('RESULT: UNAVAILABLE (target/blocker projection missing or beyond 50 m)')
        else:
            p,b,hit = result
            lines += [f'Target distance: {p["distance"]:.2f} m', f'Blocker distance: {b["distance"]:.2f} m', f'Angular overlap (test blocker): {angular_overlap_ratio(p,b)*100:.2f}%', f'BLIND: {hit is not None}', f'Detected blocker ID: {hit["blocker"]["id"] if hit else "none"}', f'EXPECTED BLOCKER MATCH: {bool(hit and hit["blocker"]["id"] == blocker.id)}']
        for line in lines:
            print(line,flush=True)
        report=args.out.with_suffix('.txt')
        report.write_text('\n'.join(lines)+'\n',encoding='utf-8')
        print('REPORT SAVED:',report.resolve(),flush=True)
        print(f'Holding scene for {args.hold:g} s. Ctrl+C to clean up.',flush=True)
        time.sleep(args.hold)
    finally:
        if camera is not None:
            try:
                camera.stop()
            except Exception as exc:
                print('Camera stop error:', exc)
            cleanup([camera])
        cleanup(actors)
        try:
            spectator.set_transform(old_view)
        except Exception as exc:
            print('Spectator restore error:',exc)
        print('Temporary scene cleanup finished.',flush=True)


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        print('Stopped by user.')
    except (RuntimeError,OSError) as exc:
        raise SystemExit(f'ERROR: {exc}')
