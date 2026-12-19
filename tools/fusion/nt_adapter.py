"""NetworkTables (NT4) adapter for the fusion service (Phase 3, F3).

Topics (string JSON payloads, see docs/schemas/nt_topics.md):
- subscribe `/photonvision/<camera>/pose` : pose observation message
- subscribe `/atj/odometry`               : odometry message
- publish   `/atj/fused_pose`             : fused pose message
"""
import json

from .odometry import decode_motion_json
from .service import FusionService

CAMERA_NAMES = ("front", "back", "left", "right")


class NTFusionAdapter:
    def __init__(self, service=None, inst=None, cameras=CAMERA_NAMES,
                 prefix="/photonvision"):
        import ntcore

        self.service = service or FusionService()
        self.inst = inst if inst is not None else ntcore.NetworkTableInstance.create()
        self.pose_subs = []
        for cam in cameras:
            topic = self.inst.getStringTopic(f"{prefix}/{cam}/pose")
            self.pose_subs.append((cam, topic.subscribe("")))
        self.odom_sub = self.inst.getStringTopic("/atj/odometry").subscribe("")
        self.fused_pub = self.inst.getStringTopic("/atj/fused_pose").publish()

    def poll(self, publish=True):
        processed = 0
        for msg in self.odom_sub.readQueue():
            try:
                t, vx, vy, omega = decode_motion_json(msg.value)
            except Exception:
                self.service.errors += 1
                continue
            self.service.on_odom(t, vx, vy, omega)
            processed += 1
        for cam, sub in self.pose_subs:
            for msg in sub.readQueue():
                self.service.on_pose(msg.value)
                processed += 1
        if processed and publish:
            self.publish()
        return processed

    def publish(self):
        self.fused_pub.set(json.dumps(self.service.fused_pose()))
        self.inst.flush()

    def close(self):
        for _, sub in self.pose_subs:
            sub.close()
        self.odom_sub.close()
        self.fused_pub.close()


def main():
    import argparse
    import time

    import ntcore

    ap = argparse.ArgumentParser(description="Run the fusion service over NetworkTables.")
    ap.add_argument("--team", type=int, default=None)
    ap.add_argument("--server", type=str, default=None)
    ap.add_argument("--cameras", nargs="+", default=list(CAMERA_NAMES))
    args = ap.parse_args()

    inst = ntcore.NetworkTableInstance.create()
    if args.server:
        inst.setServer(args.server)
    elif args.team is not None:
        inst.setServerTeam(args.team)
    if hasattr(inst, "startClient4"):
        inst.startClient4("atj-fusion")
    adapter = NTFusionAdapter(inst=inst, cameras=tuple(args.cameras))
    try:
        while True:
            adapter.poll()
            time.sleep(0.01)
    except KeyboardInterrupt:
        pass
    finally:
        adapter.close()


if __name__ == "__main__":
    main()
