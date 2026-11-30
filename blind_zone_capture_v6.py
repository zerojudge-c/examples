#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""CARLA 0.9.16: stage the existing hero and two real actors in the current world.
Two actual RGB cameras, not a drawn traffic scene. Keep the external tick owner running.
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




def project(image, loc, fov):
    inv=image.transform.get_inverse_matrix()
    xyz=(loc.x,loc.y,loc.z,1.)
    x,y,z=[sum(row[i]*xyz[i] for i in range(4)) for row in inv[:3]]
    if x<=0.1: return None
    f=image.width/(2*math.tan(math.radians(fov/2)))
    return (image.width/2+f*y/x,image.height/2-f*z/x)


def inside(image, actor, fov):
    p=project(image,actor.get_location(),fov)
    return p is not None and 10<p[0]<image.width-10 and 10<p[1]<image.height-10


def rgb_image(image):
    return Image.frombytes('RGBA',(image.width,image.height),bytes(image.raw_data),'raw','BGRA').convert('RGB')


def make_camera(world, ego, mount, w, h, fov, name, incoming):
    bp=world.get_blueprint_library().find('sensor.camera.rgb')
    for k,v in [('image_size_x',str(w)),('image_size_y',str(h)),('fov',str(fov)),('sensor_tick','0.0')]:
        bp.set_attribute(k,v)
    cam=world.spawn_actor(bp,mount,attach_to=ego,attachment_type=carla.AttachmentType.Rigid)
    def receive(img):
        try: incoming.put_nowait((name,img))
        except queue.Full: pass
    try: cam.listen(receive)
    except Exception:
        cam.destroy(); raise
    return cam


def composite(main, top, main_img, top_img, ego, blocker, target, result):
    canvas=Image.new('RGB',(1920,1080),'#F5F8FC')
    canvas.paste(main,(0,0)); canvas.paste(top,(1280,65))
    d=ImageDraw.Draw(canvas)
    d.rectangle((0,0,560,48),fill='#16263D')
    d.text((12,8),f'CARLA | HERO {ego.id} | FOLLOW RGB',font=font(26,True),fill='white')
    d.text((1298,16),'LIVE TOP CAMERA',font=font(30,True),fill='#16263D')
    # Overlay the measured angular shadow on real RGB pixels. It is a
    # horizontal geometry visualization, not a LiDAR point cloud.
    if result is not None:
        p,b,hit=result
        tf=ego.get_transform(); lo=b['angle']-b['half_width']; hi=b['angle']+b['half_width']
        if -math.pi/2<lo<hi<math.pi/2 and b['x']>0:
            local=[(b['x'],b['x']*math.tan(lo))]
            local += [(MAX_DISTANCE*math.cos(lo+(hi-lo)*i/40),MAX_DISTANCE*math.sin(lo+(hi-lo)*i/40)) for i in range(41)]
            local += [(b['x'],b['x']*math.tan(hi))]
            points=[project(top_img,tf.transform(carla.Location(x=x,y=y,z=0.05)),72) for x,y in local]
            if all(pt is not None for pt in points):
                layer=Image.new('RGBA',top.size,(0,0,0,0)); ld=ImageDraw.Draw(layer)
                ld.polygon(points,fill=(255,174,0,65))
                ld.line(points+[points[0]],fill=(255,190,30,190),width=2)
                canvas.paste(layer,(1280,65),layer); d=ImageDraw.Draw(canvas)
        if hit is not None:
            vertices=target.bounding_box.get_world_vertices(target.get_transform())
            pts=[project(top_img,v,72) for v in vertices]; pts=[p for p in pts if p is not None]
            if pts:
                poly=hull(pts)
                if len(poly)>=3:
                    xy=[(1280+x,65+y) for x,y in poly]
                    d.line(xy+[xy[0]],fill='#FF3333',width=4)
    # Labels are projected onto the actual top camera image, not drawn vehicles.
    for a,label,color in ((ego,'EGO','#0075C9'),(blocker,'BLOCKER','#536475'),(target,'TARGET','#DC2626')):
        pt=project(top_img,a.get_location(),72)
        if pt is None: continue
        x,y=1280+pt[0],65+pt[1]
        if not (1292<x<1908 and 77<y<693): continue
        txt=f'{label} {a.id}'
        f=font(20,True); tw=d.textlength(txt,font=f)
        tx=min(1908-tw-16,max(1290,x+25)); ty=max(76,min(660,y-15))
        d.line((x,y,tx,ty+15),fill='white',width=2)
        d.rounded_rectangle((tx,ty,tx+tw+14,ty+31),radius=4,fill=color)
        d.text((tx+7,ty+3),txt,font=f,fill='white')
    d.text((1300,725),'GEOMETRIC BLIND ZONE',font=font(27,True),fill='#16263D')
    if result is None:
        d.text((1300,770),'RESULT UNAVAILABLE',font=font(30,True),fill='#DC2626')
    else:
        p,b,hit=result
        d.text((1300,770),f'BLIND: {"TRUE" if hit else "FALSE"}',font=font(38,True),fill='#DC2626' if hit else '#16263D')
        for i,line in enumerate([f'Blocker: {b["distance"]:.2f} m',f'Target: {p["distance"]:.2f} m',f'Angular overlap: {angular_overlap_ratio(p,b)*100:.1f}%',f'Detected blocker: {hit["blocker"]["id"] if hit else "none"}']):
            d.text((1300,825+i*42),line,font=font(26,i==2),fill='#16263D')
    d.text((1300,1010),f'RGB frame {main_img.frame} (both cameras)',font=font(20),fill='#52677A')
    d.text((1300,1038),'Geometry sampled separately | S: save',font=font(20),fill='#52677A')
    return canvas


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--host',default='127.0.0.1'); ap.add_argument('--port',type=int,default=2000)
    ap.add_argument('--ego-id',type=int); ap.add_argument('--hold',type=float,default=0)
    ap.add_argument('--clear-traffic',action='store_true',help='Permanently delete current autopilot NPCs and pedestrians.')
    ap.add_argument('--resume-autopilot',action='store_true',help='Resume hero autopilot at the new location on exit (TM 8000).')
    ap.add_argument('--out',type=Path,default=Path('blind_zone_capture_v6.png'))
    args=ap.parse_args()
    if args.hold<0: ap.error('--hold must be >= 0')
    try: import pygame
    except ImportError: raise RuntimeError('Install pygame: py -3.10 -m pip install pygame pillow')
    pygame.display.init()
    info=pygame.display.Info(); scale=min(1.,max(.3,(info.current_w-60)/1920),max(.3,(info.current_h-100)/1080))
    size=(int(1920*scale),int(1080*scale)); screen=pygame.display.set_mode(size)
    pygame.display.set_caption('CARLA REAL RGB | S: save | ESC: exit')
    screen.fill((22,38,61)); pygame.display.flip()
    actors=[]; cameras=[]; ego=None; changed=False
    try:
        client=carla.Client(args.host,args.port); client.set_timeout(10)
        world=client.get_world(); print('MAP:',world.get_map().name,flush=True)
        if world.get_settings().no_rendering_mode: raise RuntimeError('CARLA no_rendering_mode is enabled.')
        end=time.monotonic()+15
        while time.monotonic()<end:
            vs=list(world.get_actors().filter('vehicle.*'))
            matches=[a for a in vs if (a.id==args.ego_id if args.ego_id is not None else (a.attributes.get('role_name') in ('hero','car_01') or a.attributes.get('ros_name')=='car_01'))]
            if len(matches)==1: ego=matches[0]; break
            if len(matches)>1: raise RuntimeError('Multiple ego actors. Specify --ego-id.')
            time.sleep(.5)
        if ego is None: raise RuntimeError('Existing hero not found. Start ego_vehicle.py or specify current --ego-id.')
        print('EXISTING HERO:',ego.id,ego.type_id,flush=True)
        if args.clear_traffic:
            # Same clear behavior as V5, but always exclude explicitly selected ego.
            if ego.attributes.get('role_name')=='autopilot' and ego.attributes.get('ros_name') not in ('hero','car_01','car_02'):
                raise RuntimeError('Selected ego would be deleted by --clear-traffic; use actual hero.')
            clear_traffic(world)
        print('Searching for clear straight lane in CURRENT world...',flush=True)
        choices=candidates(world); print('Candidate lanes:',len(choices),flush=True)
        for _,poses in choices[:30]:
            try:
                actors.append(spawn_test(world,poses[1],['vehicle.carlamotors.firetruck','vehicle.mercedes.sprinter'],'blind_test_blocker','80,80,80'))
                actors.append(spawn_test(world,poses[2],['vehicle.audi.tt','vehicle.tesla.model3'],'blind_test_target','220,30,30'))
                break
            except RuntimeError as e:
                print('Retry:',e,flush=True); cleanup(actors); actors.clear()
        if len(actors)!=2: raise RuntimeError('No clear straight lane / spawn failed.')
        blocker,target=actors
        ego.set_autopilot(False,8000); changed=True
        ego.apply_control(carla.VehicleControl(throttle=0.,brake=1.,hand_brake=True))
        ego.set_target_velocity(carla.Vector3D(0.,0.,0.)); ego.set_target_angular_velocity(carla.Vector3D(0.,0.,0.))
        ego.set_simulate_physics(False); ego.set_transform(poses[0])
        print(f'STAGED REAL ACTORS: existing hero={ego.id}, blocker={blocker.id}, target={target.id}',flush=True)
        # Existing ego_vehicle.py owns the spectator and will follow the moved hero.
        # These cameras are also rigidly attached to that SAME actor.
        incoming=queue.Queue(maxsize=12)
        cameras.append(make_camera(world,ego,carla.Transform(carla.Location(x=-8.,z=4.),carla.Rotation(pitch=-15)),1280,1080,90,'main',incoming))
        cameras.append(make_camera(world,ego,carla.Transform(carla.Location(x=12.5,z=37.),carla.Rotation(pitch=-90)),640,640,72,'top',incoming))
        first=world.get_snapshot().frame
        buffers={'main':{},'top':{}}; start=time.monotonic(); last_received=start; ready=None; last=None; saved=False; request=False
        clock=pygame.time.Clock()
        print('Waiting for paired RGB frames. Keep external tick owner running.',flush=True)
        def save(data):
            a,b,c,r,frame=data; out=args.out; out.parent.mkdir(parents=True,exist_ok=True)
            c.save(out); a.save(out.with_name(out.stem+'_main.png')); b.save(out.with_name(out.stem+'_top.png'))
            lines=[f'Existing hero={ego.id}, blocker={blocker.id}, target={target.id}',f'Both actual RGB cameras frame={frame}; geometry sampled separately (stationary actors).','Archived geometric algorithm; not LiDAR-only or ROS 2.']
            if r is not None:
                p,bl,hit=r
                lines.extend([f'Target distance: {p["distance"]:.2f} m',f'Blocker distance: {bl["distance"]:.2f} m',f'Angular overlap: {angular_overlap_ratio(p,bl)*100:.2f}%',f'BLIND: {hit is not None}',f'Detected blocker ID: {hit["blocker"]["id"] if hit else "none"}',f'EXPECTED BLOCKER MATCH: {bool(hit and hit["blocker"]["id"]==blocker.id)}'])
            else: lines.append('RESULT UNAVAILABLE')
            out.with_suffix('.txt').write_text('\n'.join(lines)+'\n',encoding='utf-8')
            print('\n'.join(lines),flush=True); print('CAPTURE SAVED:',out.resolve(),flush=True)
        while True:
            now=time.monotonic()
            for event in pygame.event.get():
                if event.type==pygame.QUIT or (event.type==pygame.KEYDOWN and event.key==pygame.K_ESCAPE): return
                if event.type==pygame.KEYDOWN and event.key==pygame.K_s: request=True
            if ready is not None and args.hold>0 and now-ready>=args.hold: break
            if now-last_received>25 or (ready is None and now-start>50): raise RuntimeError('No valid paired RGB frames. Check external tick owner / rendering.')
            while True:
                try: name,img=incoming.get_nowait()
                except queue.Empty: break
                last_received=now; buffers[name][img.frame]=img
                for f in sorted(buffers[name])[:-12]: del buffers[name][f]
            common=set(buffers['main']) & set(buffers['top'])
            if common:
                f=max(common); mi=buffers['main'][f]; ti=buffers['top'][f]
                for name in buffers:
                    for k in list(buffers[name]):
                        if k<=f: del buffers[name][k]
                if f>=first+20 and inside(mi,ego,90) and inside(mi,blocker,90) and all(inside(ti,a,72) for a in (ego,blocker,target)):
                    if ready is None: ready=now; print('BOTH RGB CAMERAS READY:',f,flush=True)
                    a,b=rgb_image(mi),rgb_image(ti); result=test_geometry(world,ego,blocker,target)
                    c=composite(a,b,mi,ti,ego,blocker,target,result); last=(a,b,c,result,f)
                    surface=pygame.image.fromstring(c.tobytes(),c.size,'RGB')
                    if size!=c.size: surface=pygame.transform.smoothscale(surface,size)
                    screen.blit(surface,(0,0)); pygame.display.flip()
                    if not saved: save(last); saved=True
            if request and last is not None: save(last); request=False
            clock.tick(20)
    finally:
        for cam in cameras:
            try: cam.stop()
            except Exception: pass
        cleanup(cameras); cleanup(actors)
        if changed and ego is not None:
            try:
                if ego.is_alive:
                    ego.set_simulate_physics(True)
                    ego.apply_control(carla.VehicleControl(throttle=0.,brake=1.,hand_brake=not args.resume_autopilot))
                    if args.resume_autopilot: ego.set_autopilot(True,8000)
                    print('Hero preserved at new location; autopilot resumed.' if args.resume_autopilot else 'Hero preserved at new location; parked, autopilot OFF.',flush=True)
            except Exception as e: print('Hero cleanup:',e,flush=True)
        pygame.quit()

if __name__=='__main__':
    try: main()
    except KeyboardInterrupt: print('Stopped by user.')
    except (RuntimeError,OSError) as e: raise SystemExit(f'ERROR: {e}')
