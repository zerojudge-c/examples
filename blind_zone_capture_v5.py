#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""CARLA 0.9.16 live ego chase camera with a measured blind-zone inset.
--clear-traffic deletes autopilot NPCs and pedestrians in the current world.
Existing hero and world settings are preserved. Keep the simulation tick owner running.
"""
import argparse
import math
import queue
from functools import lru_cache
import time
from pathlib import Path
import carla
from PIL import Image, ImageDraw, ImageFont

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
        if clearance < 18.0:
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


def clear_traffic(world):
    """Explicit destructive option. Preserve hero and any non-autopilot vehicle."""
    actors = list(world.get_actors())
    walkers = [a for a in actors if a.type_id.startswith('walker.pedestrian.')]
    walker_ids = {a.id for a in walkers}
    controllers = [a for a in actors if a.type_id == 'controller.ai.walker'
                   and a.parent is not None and a.parent.id in walker_ids]
    vehicles = [a for a in actors if a.type_id.startswith('vehicle.')
                and a.attributes.get('role_name') == 'autopilot'
                and a.attributes.get('ros_name') not in ('hero', 'car_01', 'car_02')]
    print(f'CLEAR TRAFFIC: {len(vehicles)} autopilot vehicles, {len(walkers)} pedestrians. Not restored automatically.', flush=True)
    for a in controllers:
        try:
            a.stop()
        except RuntimeError as exc:
            print('Controller stop:', exc, flush=True)
    cleanup(controllers)
    cleanup(walkers)
    cleanup(vehicles)
    time.sleep(1.)


@lru_cache(maxsize=64)
def font(size, bold=False):
    paths = [Path('C:/Windows/Fonts') / ('arialbd.ttf' if bold else 'arial.ttf'),
             Path('/usr/share/fonts/truetype/dejavu') / ('DejaVuSans-Bold.ttf' if bold else 'DejaVuSans.ttf')]
    for path in paths:
        try:
            return ImageFont.truetype(str(path), size)
        except OSError:
            pass
    return ImageFont.load_default()


def hull(points):
    points = sorted(set(points))
    if len(points) < 3:
        return points
    def cross(o,a,b):
        return (a[0]-o[0])*(b[1]-o[1])-(a[1]-o[1])*(b[0]-o[0])
    lower, upper = [], []
    for p in points:
        while len(lower)>1 and cross(lower[-2],lower[-1],p)<=0:
            lower.pop()
        lower.append(p)
    for p in reversed(points):
        while len(upper)>1 and cross(upper[-2],upper[-1],p)<=0:
            upper.pop()
        upper.append(p)
    return lower[:-1]+upper[:-1]


def footprint(actor, ego_tf):
    return hull([world_to_ego(v,ego_tf) for v in actor.bounding_box.get_world_vertices(actor.get_transform())])


def compose(rgb, ego, blocker, target, result, frame):
    # Static scene: all three cars have physics disabled. RGB and actor geometry
    # are still separate samples, not a frame-synchronized sensor fusion result.
    canvas = Image.new('RGB', (1920,1080), '#F5F8FC')
    canvas.paste(rgb, (0,0))
    d = ImageDraw.Draw(canvas)
    d.rounded_rectangle((18,18,545,100),radius=10,fill='#16263D')
    d.text((35,25),'EGO FOLLOW CAMERA',font=font(31,True),fill='white')
    d.text((35,64),'Live RGB | S: Save   Esc: Exit',font=font(21),fill='#CFE6F9')
    d.rectangle((1280,0,1919,1079),fill='#F5F8FC')
    d.text((1310,24),'BLIND ZONE VIEW',font=font(34,True),fill='#16263D')
    d.text((1312,70),'Live actor geometry | Top view',font=font(23),fill='#52677A')
    # Ego-relative forward (+x) is up; lateral (+y) is right.
    left,top,right,bottom=1308,112,1890,810
    d.rounded_rectangle((left,top,right,bottom),radius=15,fill='#536475')
    cx,cy,scale=1599,735,11.6
    def xy(x,y):
        return (cx+y*scale,cy-x*scale)
    for side in (-1.8,1.8):
        for x in range(-4,53,5):
            d.line([xy(x,side),xy(x+2.5,side)],fill='#E5ECF3',width=3)
    tf=ego.get_transform()
    p=b=hit=None
    if result is not None:
        p,b,hit=result
        # Angular sector behind the blocker center plane, to configured 50 m.
        # This illustrates the exact angular interval used for overlap, not LiDAR rays.
        lo=b['angle']-b['half_width']; hi=b['angle']+b['half_width']
        if -math.pi/2 < lo < hi < math.pi/2 and b['x']>0:
            edge=[xy(b['x'],b['x']*math.tan(lo))]
            edge += [xy(MAX_DISTANCE*math.cos(lo+(hi-lo)*i/40), MAX_DISTANCE*math.sin(lo+(hi-lo)*i/40)) for i in range(41)]
            edge += [xy(b['x'],b['x']*math.tan(hi))]
            # Draw into a cropped layer so the wedge cannot extend beyond the panel.
            layer=Image.new('RGBA',(right-left+1,bottom-top+1),(0,0,0,0))
            ld=ImageDraw.Draw(layer)
            ld.polygon([(x-left,y-top) for x,y in edge],fill=(245,170,40,115))
            canvas.paste(layer,(left,top),layer)
            d=ImageDraw.Draw(canvas)
            d.text((1328,130),'Angular shadow',font=font(22,True),fill='#FFD174')
            d.text((1328,158),'50 m range limit',font=font(18),fill='#FFFFFF')
    colors=['#0075C9','#34465A','#DC2626']
    for actor,color,label in zip((ego,blocker,target),colors,('EGO','BLOCKER','TARGET')):
        poly=[xy(x,y) for x,y in footprint(actor,tf)]
        if len(poly)>=3:
            d.polygon(poly,fill=color,outline='white',width=2)
        x,y=world_to_ego(actor.get_location(),tf)
        px,py=xy(x,y)
        d.line((px+20,py,px+63,py),fill='white',width=2)
        d.text((px+69,py-12),f'{label} {actor.id}',font=font(20,True),fill='white')
        if label=='TARGET' and hit is not None:
            d.rectangle((px-24,py-40,px+24,py+40),outline='#FF6161',width=3)
    d.text((1320,824),f'BLIND: {"TRUE" if hit else "FALSE"}' if p is not None else 'BLIND: UNAVAILABLE',font=font(34,True),fill='#DC2626' if hit else '#16263D')
    if p is not None:
        d.text((1320,875),f'Target: {p["distance"]:.2f} m  |  Blocker: {b["distance"]:.2f} m',font=font(23),fill='#16263D')
        d.text((1320,913),f'Angular overlap: {angular_overlap_ratio(p,b)*100:.1f}%',font=font(26,True),fill='#16263D')
        d.text((1320,951),f'Threshold: {OCCLUSION_THRESHOLD*100:.0f}% | Gap: {MIN_DISTANCE_GAP:g} m',font=font(22),fill='#34465A')
        d.text((1320,985),f'Detected blocker: {hit["blocker"]["id"] if hit else "none"}',font=font(22),fill='#34465A')
    d.text((1320,1031),f'RGB frame {frame} | geometry sampled separately',font=font(18),fill='#52677A')
    return canvas




def camera_contains(image, actor):
    """Reject frames whose reported camera pose cannot see the actor center.
    Frustum test only; it cannot certify that rendered pixels are unobstructed.
    """
    tf=actor.get_transform()
    bb=actor.bounding_box
    pt=tf.transform(carla.Location(x=bb.location.x,y=bb.location.y,z=bb.location.z))
    inv=image.transform.get_inverse_matrix()
    xyz=(pt.x,pt.y,pt.z,1.0)
    x,y,z=[sum(row[i]*xyz[i] for i in range(4)) for row in inv[:3]]
    if x<=0.1: return False
    half=math.tan(math.radians(90/2))
    return abs(y/x)<half*.95 and abs(z/x)<half*image.height/image.width*.95


def report_and_save(out, rgb, canvas, ego, blocker, target, result, frame):
    out.parent.mkdir(parents=True,exist_ok=True)
    raw=out.with_name(out.stem+'_raw.png')
    rgb.save(raw)
    canvas.save(out)
    lines=['Archived blind_zone_lidar_v2.py geometry functions; not LiDAR-only or ROS 2.',
           'Rigid RGB chase camera attached to temporary test ego. Test vehicles are static.',
           f'ego={ego.id}, blocker={blocker.id}, target={target.id}',
           f'RGB frame {frame}; geometry sampled separately.']
    if result is None: lines.append('RESULT UNAVAILABLE')
    else:
        p,b,hit=result
        lines += [f'Target distance: {p["distance"]:.2f} m',f'Blocker distance: {b["distance"]:.2f} m',
                  f'Angular overlap: {angular_overlap_ratio(p,b)*100:.2f}%',f'BLIND: {hit is not None}',
                  f'Detected blocker ID: {hit["blocker"]["id"] if hit else "none"}',
                  f'EXPECTED BLOCKER MATCH: {bool(hit and hit["blocker"]["id"]==blocker.id)}']
    out.with_suffix('.txt').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print('\n'.join(lines),flush=True)
    print('CAPTURE SAVED:',out.resolve(),flush=True)
    print('RAW SAVED:',raw.resolve(),flush=True)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--host',default='127.0.0.1')
    ap.add_argument('--port',type=int,default=2000)
    ap.add_argument('--hold',type=float,default=120.,help='Live window duration; 0 = until closed.')
    ap.add_argument('--out',type=Path,default=Path('blind_zone_capture_v5.png'))
    ap.add_argument('--clear-traffic',action='store_true',help='DELETE autopilot NPCs and pedestrians; not restored.')
    args=ap.parse_args()
    if args.hold<0: ap.error('--hold must be non-negative')
    # Test graphical dependencies before modifying the world.
    try: import pygame
    except ImportError: raise RuntimeError('Install pygame: py -3.10 -m pip install pygame pillow')
    pygame.display.init()
    info=pygame.display.Info()
    scale=min(1.,max(.3,(info.current_w-60)/1920),max(.3,(info.current_h-100)/1080))
    window_size=(int(1920*scale),int(1080*scale))
    screen=pygame.display.set_mode(window_size)
    pygame.display.set_caption('CARLA | Live ego camera + blind zone | S: save | ESC: exit')
    screen.fill((20,35,50)); pygame.display.flip()
    actors=[]; camera=None
    try:
        client=carla.Client(args.host,args.port); client.set_timeout(10.)
        world=client.get_world()
        print('MAP:',world.get_map().name,flush=True)
        if world.get_settings().no_rendering_mode: raise RuntimeError('RGB camera needs rendering enabled.')
        for _ in range(20):
            if len(world.get_actors().filter('vehicle.*')): break
            time.sleep(.5)
        if args.clear_traffic: clear_traffic(world)
        print('Searching for clear straight lane...',flush=True)
        choices=candidates(world)
        print('Candidate lanes:',len(choices),flush=True)
        if not choices: raise RuntimeError('No free straight lane found.')
        for _,poses in choices[:30]:
            try:
                actors.append(spawn_test(world,poses[0],['vehicle.tesla.model3'],'blind_test_ego','0,100,220'))
                actors.append(spawn_test(world,poses[1],['vehicle.mercedes.sprinter','vehicle.carlamotors.firetruck'],'blind_test_blocker','80,80,80'))
                actors.append(spawn_test(world,poses[2],['vehicle.audi.tt','vehicle.tesla.model3'],'blind_test_target','220,30,30'))
                break
            except RuntimeError as exc:
                print('Spawn retry:',exc,flush=True); cleanup(actors); actors.clear()
        if len(actors)!=3: raise RuntimeError('Could not spawn three cars.')
        ego,blocker,target=actors
        print(f'TEST ACTORS: ego={ego.id}, blocker={blocker.id}, target={target.id}',flush=True)
        # Transform is RELATIVE to the ego, not a fixed world camera. Do not
        # change spectator: another script may own the CARLA spectator view.
        bp=world.get_blueprint_library().find('sensor.camera.rgb')
        for k,v in [('image_size_x','1280'),('image_size_y','1080'),('fov','90'),('sensor_tick','0.1')]: bp.set_attribute(k,v)
        mount=carla.Transform(carla.Location(x=-8.5,z=3.3),carla.Rotation(pitch=-12))
        camera=world.spawn_actor(bp,mount,attach_to=ego,attachment_type=carla.AttachmentType.Rigid)
        first_frame=world.get_snapshot().frame
        frames=queue.Queue(maxsize=1)
        def receive(image):
            try: frames.put_nowait(image)
            except queue.Full:
                try: frames.get_nowait()
                except queue.Empty: pass
                try: frames.put_nowait(image)
                except queue.Full: pass
        camera.listen(receive)
        start=time.monotonic(); last_received=start; ready_at=None
        last=None; save_requested=False; auto_saved=False; seen=0; clock=pygame.time.Clock()
        print('Waiting for live attached camera frames. Keep the simulation tick owner running.',flush=True)
        while True:
            now=time.monotonic()
            for event in pygame.event.get():
                if event.type==pygame.QUIT or (event.type==pygame.KEYDOWN and event.key==pygame.K_ESCAPE): return
                if event.type==pygame.KEYDOWN and event.key==pygame.K_s: save_requested=True
            if ready_at is not None and args.hold>0 and now-ready_at>=args.hold: break
            if now-last_received>25: raise RuntimeError('No new RGB frames for 25 s. Keep the simulation tick owner running.')
            if ready_at is None and now-start>35: raise RuntimeError('No usable post-spawn RGB frames. Check camera and rendering.')
            try: image=frames.get_nowait()
            except queue.Empty: image=None
            if image is not None:
                last_received=now; seen+=1
                # GPU sensor frames can lag. Require several new frames after spawn,
                # and confirm ego + blocker are within the camera frustum.
                if seen>=5 and image.frame>=first_frame+10 and camera_contains(image,ego) and camera_contains(image,blocker):
                    if ready_at is None:
                        ready_at=now
                        print(f'LIVE CAMERA READY | RGB frame={image.frame} | attached ego={ego.id}',flush=True)
                    rgb=Image.frombytes('RGBA',(image.width,image.height),bytes(image.raw_data),'raw','BGRA').convert('RGB')
                    result=test_geometry(world,ego,blocker,target)
                    canvas=compose(rgb,ego,blocker,target,result,image.frame)
                    last=(rgb,canvas,result,image.frame)
                    surface=pygame.image.fromstring(canvas.tobytes(),canvas.size,'RGB')
                    if window_size!=canvas.size: surface=pygame.transform.smoothscale(surface,window_size)
                    screen.blit(surface,(0,0)); pygame.display.flip()
                    if not auto_saved:
                        report_and_save(args.out,rgb,canvas,ego,blocker,target,result,image.frame)
                        auto_saved=True
                        print('Press S when the picture looks correct; ESC closes the test.',flush=True)
            if save_requested and last is not None:
                rgb,canvas,result,frame=last
                report_and_save(args.out,rgb,canvas,ego,blocker,target,result,frame)
                save_requested=False
            clock.tick(30)
    finally:
        if camera is not None:
            try: camera.stop()
            except Exception as exc: print('Camera stop:',exc,flush=True)
            cleanup([camera])
        cleanup(actors)
        pygame.quit()
        print('Temporary scene cleanup finished. Cleared NPCs are not restored.',flush=True)

if __name__=='__main__':
    try: main()
    except KeyboardInterrupt: print('Stopped by user.')
    except (RuntimeError,OSError) as exc: raise SystemExit(f'ERROR: {exc}')
