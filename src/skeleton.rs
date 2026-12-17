//! Full-body skeleton — 22 joint hierarchical model
//!
//! 全身骨格の階層構造と FK 伝播。
//! VR/モーションキャプチャ向けの標準的な関節配置。
//!
//! # Forward kinematics
//!
//! Each joint has a world rotation and a world position, computed in index order (a parent
//! comes before its children):
//!
//! - world rotation = parent's world rotation · `R(local_rotation)` (a root: `R(local_rotation)`)
//! - world position = parent's world position + parent's world rotation · `local_position`
//!   (a root: `local_position`)
//!
//! so a joint's own rotation turns the offsets of its children, not its own position: bending
//! the elbow (`LeftLowerArm`) moves the hand. `R(e)` for Euler angles `e` (radians) is
//! `Rz(e.z) · Ry(e.y) · Rx(e.x)`: about the parent frame's X axis first, then Y, then Z, each a
//! right-handed rotation. Sine and cosine come from `alice_det_math::sin_cos`, so the same
//! angles give the same bits on every target. Where a rotation is the identity because every
//! angle on the way up is exactly zero, the product is not taken and the position is the
//! translation-only sum, so a rest pose keeps its bits (a `-0.0` offset stays `-0.0`).
//!
//! License: LicenseRef-Proprietary
//! Author: Moroya Sakamoto

use crate::joint::Vec3k;
use alloc::vec::Vec;

/// 骨格関節 ID。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum BoneId {
    /// 腰 (ルート)。
    Hips = 0,
    /// 脊椎。
    Spine,
    /// 胸。
    Chest,
    /// 首。
    Neck,
    /// 頭。
    Head,
    /// 左肩。
    LeftShoulder,
    /// 左上腕。
    LeftUpperArm,
    /// 左前腕。
    LeftLowerArm,
    /// 左手首。
    LeftHand,
    /// 右肩。
    RightShoulder,
    /// 右上腕。
    RightUpperArm,
    /// 右前腕。
    RightLowerArm,
    /// 右手首。
    RightHand,
    /// 左大腿。
    LeftUpperLeg,
    /// 左下腿。
    LeftLowerLeg,
    /// 左足首。
    LeftFoot,
    /// 左つま先。
    LeftToe,
    /// 右大腿。
    RightUpperLeg,
    /// 右下腿。
    RightLowerLeg,
    /// 右足首。
    RightFoot,
    /// 右つま先。
    RightToe,
    /// 左足IKターゲット。
    LeftFootIk,
    /// 右足IKターゲット。
    RightFootIk,
}

/// 骨格関節の総数。
pub const BONE_COUNT: usize = 22;

/// 骨格関節データ。
#[derive(Debug, Clone)]
pub struct SkeletonJoint {
    /// 関節 ID。
    pub id: BoneId,
    /// 親関節インデックス (ルートは `None`)。
    pub parent: Option<usize>,
    /// ローカル位置 (親からのオフセット)。
    pub local_position: Vec3k,
    /// ローカル回転 (オイラー角、ラジアン): `Rz(z) · Ry(y) · Rx(x)`, turning this joint's
    /// children (see the [module documentation](self))
    pub local_rotation: Vec3k,
    /// ワールド位置 (FK計算後)。
    pub world_position: Vec3k,
    /// ボーン長 (メートル)。
    pub bone_length: f32,
}

impl SkeletonJoint {
    /// This joint with every NaN replaced by the canonical NaN (ALICE-Law G4, `src/nan.rs`)
    #[must_use]
    pub(crate) fn canonical(self) -> Self {
        use crate::nan::{canon, canon3};
        Self {
            local_position: canon3(self.local_position),
            local_rotation: canon3(self.local_rotation),
            world_position: canon3(self.world_position),
            bone_length: canon(self.bone_length),
            ..self
        }
    }
}

/// 全身骨格モデル。
#[derive(Debug, Clone)]
pub struct Skeleton {
    /// 全関節。
    pub joints: Vec<SkeletonJoint>,
    /// 身長 (メートル)。
    pub height: f32,
}

impl Skeleton {
    /// This skeleton with every NaN replaced by the canonical NaN (ALICE-Law G4, `src/nan.rs`)
    #[must_use]
    pub(crate) fn canonical(self) -> Self {
        Self {
            joints: self
                .joints
                .into_iter()
                .map(SkeletonJoint::canonical)
                .collect(),
            height: crate::nan::canon(self.height),
        }
    }
}

/// デフォルトの親子関係テーブル。
const PARENT_TABLE: [Option<usize>; BONE_COUNT] = [
    None,     // Hips
    Some(0),  // Spine -> Hips
    Some(1),  // Chest -> Spine
    Some(2),  // Neck -> Chest
    Some(3),  // Head -> Neck
    Some(2),  // LeftShoulder -> Chest
    Some(5),  // LeftUpperArm -> LeftShoulder
    Some(6),  // LeftLowerArm -> LeftUpperArm
    Some(7),  // LeftHand -> LeftLowerArm
    Some(2),  // RightShoulder -> Chest
    Some(9),  // RightUpperArm -> RightShoulder
    Some(10), // RightLowerArm -> RightUpperArm
    Some(11), // RightHand -> RightLowerArm
    Some(0),  // LeftUpperLeg -> Hips
    Some(13), // LeftLowerLeg -> LeftUpperLeg
    Some(14), // LeftFoot -> LeftLowerLeg
    Some(15), // LeftToe -> LeftFoot
    Some(0),  // RightUpperLeg -> Hips
    Some(17), // RightLowerLeg -> RightUpperLeg
    Some(18), // RightFoot -> RightLowerLeg
    Some(19), // RightToe -> RightFoot
    Some(0),  // LeftFootIk -> Hips (virtual)
];

/// デフォルトのボーン長テーブル (身長1.7mの標準体型)。
const BONE_LENGTHS: [f32; BONE_COUNT] = [
    0.00, // Hips (root)
    0.18, // Spine
    0.20, // Chest
    0.12, // Neck
    0.10, // Head
    0.15, // LeftShoulder
    0.28, // LeftUpperArm
    0.25, // LeftLowerArm
    0.08, // LeftHand
    0.15, // RightShoulder
    0.28, // RightUpperArm
    0.25, // RightLowerArm
    0.08, // RightHand
    0.42, // LeftUpperLeg
    0.40, // LeftLowerLeg
    0.08, // LeftFoot
    0.05, // LeftToe
    0.42, // RightUpperLeg
    0.40, // RightLowerLeg
    0.08, // RightFoot
    0.05, // RightToe
    0.00, // LeftFootIk (virtual)
];

/// Each bone's direction in the placeholder T-pose, on the VRM 1.0 axes: +Y up, the character
/// faces +Z, the character's left is +X. The spine, neck and head go up, the shoulders and arms
/// go out horizontally (left +X, right -X), the legs go down and the feet and toes forward.
/// Directions only: the lengths are [`BONE_LENGTHS`]. The zero-length bones (the root and the
/// virtual IK target) take +Y and stay at their parent.
const BONE_DIRECTIONS: [[f32; 3]; BONE_COUNT] = [
    [0.0, 1.0, 0.0],  // Hips (root)
    [0.0, 1.0, 0.0],  // Spine
    [0.0, 1.0, 0.0],  // Chest
    [0.0, 1.0, 0.0],  // Neck
    [0.0, 1.0, 0.0],  // Head
    [1.0, 0.0, 0.0],  // LeftShoulder
    [1.0, 0.0, 0.0],  // LeftUpperArm
    [1.0, 0.0, 0.0],  // LeftLowerArm
    [1.0, 0.0, 0.0],  // LeftHand
    [-1.0, 0.0, 0.0], // RightShoulder
    [-1.0, 0.0, 0.0], // RightUpperArm
    [-1.0, 0.0, 0.0], // RightLowerArm
    [-1.0, 0.0, 0.0], // RightHand
    [0.0, -1.0, 0.0], // LeftUpperLeg
    [0.0, -1.0, 0.0], // LeftLowerLeg
    [0.0, 0.0, 1.0],  // LeftFoot
    [0.0, 0.0, 1.0],  // LeftToe
    [0.0, -1.0, 0.0], // RightUpperLeg
    [0.0, -1.0, 0.0], // RightLowerLeg
    [0.0, 0.0, 1.0],  // RightFoot
    [0.0, 0.0, 1.0],  // RightToe
    [0.0, 1.0, 0.0],  // LeftFootIk (virtual)
];

impl Skeleton {
    /// 標準体型の骨格を生成 (身長 1.7m)。
    #[must_use]
    pub fn default_humanoid() -> Self {
        Self::with_height(1.70)
    }

    /// 指定身長の骨格を生成。
    ///
    /// The placeholder pose is a T-pose on the VRM 1.0 axes (+Y up, facing +Z, the character's
    /// left is +X): each joint sits at its parent plus its bone's direction
    /// (`BONE_DIRECTIONS`) times its bone's length (`BONE_LENGTHS × height / 1.70`), with the
    /// hips at the origin. The joint span (hips-relative joint ends), not stature: there is no
    /// skull-top or sole joint, so the head joint is at (0.18 + 0.20 + 0.12 + 0.10) · h / 1.70
    /// above the hips and the ankles (0.42 + 0.40) · h / 1.70 below. The placeholder has no hip
    /// width: both legs hang from the hips at x = 0 and coincide.
    #[must_use]
    pub fn with_height(height: f32) -> Self {
        let scale = height / 1.70;

        let all_bones: [BoneId; BONE_COUNT] = [
            BoneId::Hips,
            BoneId::Spine,
            BoneId::Chest,
            BoneId::Neck,
            BoneId::Head,
            BoneId::LeftShoulder,
            BoneId::LeftUpperArm,
            BoneId::LeftLowerArm,
            BoneId::LeftHand,
            BoneId::RightShoulder,
            BoneId::RightUpperArm,
            BoneId::RightLowerArm,
            BoneId::RightHand,
            BoneId::LeftUpperLeg,
            BoneId::LeftLowerLeg,
            BoneId::LeftFoot,
            BoneId::LeftToe,
            BoneId::RightUpperLeg,
            BoneId::RightLowerLeg,
            BoneId::RightFoot,
            BoneId::RightToe,
            BoneId::LeftFootIk,
        ];

        let joints = all_bones
            .iter()
            .enumerate()
            .map(|(i, &id)| {
                let bone_length = BONE_LENGTHS[i] * scale;
                let [dx, dy, dz] = BONE_DIRECTIONS[i];
                SkeletonJoint {
                    id,
                    parent: PARENT_TABLE[i],
                    local_position: Vec3k::new(
                        dx * bone_length,
                        dy * bone_length,
                        dz * bone_length,
                    ),
                    local_rotation: Vec3k::ZERO,
                    world_position: Vec3k::ZERO,
                    bone_length,
                }
            })
            .collect();

        let mut skel = Self { joints, height };
        skel.update_world_positions();
        skel.canonical()
    }

    /// FK: ローカル回転とローカル位置からワールド位置を計算 (see the
    /// [module documentation](self))
    pub fn update_world_positions(&mut self) {
        let rotations = self.world_rotations();
        for i in 0..self.joints.len() {
            let local = self.joints[i].local_position;
            let world_pos = if let Some(parent_idx) = self.joints[i].parent {
                let parent_world = self.joints[parent_idx].world_position;
                match rotations[parent_idx] {
                    None => parent_world + local,
                    Some(r) => parent_world + r.apply(local),
                }
            } else {
                local
            };
            self.joints[i].world_position = crate::nan::canon3(world_pos);
        }
    }

    /// The world rotation of every joint in index order; `None` where it is the identity
    /// because every local rotation from the root down to the joint is exactly zero.
    fn world_rotations(&self) -> Vec<Option<Rot3>> {
        let mut out: Vec<Option<Rot3>> = Vec::with_capacity(self.joints.len());
        for j in &self.joints {
            let parent = j.parent.and_then(|p| out[p]);
            let e = j.local_rotation;
            let local_is_zero = e.x == 0.0 && e.y == 0.0 && e.z == 0.0;
            out.push(match (parent, local_is_zero) {
                (parent, true) => parent,
                (None, false) => Some(Rot3::from_euler(e)),
                (Some(p), false) => Some(p.mul(Rot3::from_euler(e))),
            });
        }
        out
    }

    /// 関節数。
    #[must_use]
    pub const fn joint_count(&self) -> usize {
        self.joints.len()
    }

    /// 関節を ID で検索。
    #[must_use]
    pub fn find_joint(&self, id: BoneId) -> Option<&SkeletonJoint> {
        self.joints.iter().find(|j| j.id == id)
    }

    /// 関節のワールド位置を取得。
    #[must_use]
    pub fn joint_world_position(&self, id: BoneId) -> Option<Vec3k> {
        self.find_joint(id)
            .map(|j| crate::nan::canon3(j.world_position))
    }

    /// The world axes of a joint's frame: the images of its local X, Y and Z axes under its
    /// world rotation (the columns of the rotation matrix), each a unit vector up to rounding
    #[must_use]
    pub fn joint_world_axes(&self, id: BoneId) -> Option<[Vec3k; 3]> {
        let i = self.joints.iter().position(|j| j.id == id)?;
        let r = self.world_rotations()[i].unwrap_or(Rot3::IDENTITY);
        Some([0, 1, 2].map(|c| crate::nan::canon3(r.column(c))))
    }

    /// 関節のローカル回転を設定し、ワールド位置を計算し直す。
    pub fn set_rotation(&mut self, id: BoneId, rotation: Vec3k) {
        if let Some(j) = self.joints.iter_mut().find(|j| j.id == id) {
            j.local_rotation = crate::nan::canon3(rotation);
            self.update_world_positions();
        }
    }

    /// 全関節のローカル回転をリセット。
    pub fn reset_pose(&mut self) {
        for j in &mut self.joints {
            j.local_rotation = Vec3k::ZERO;
        }
        self.update_world_positions();
    }

    /// 2関節間の距離。
    #[must_use]
    pub fn distance_between(&self, a: BoneId, b: BoneId) -> Option<f32> {
        let pa = self.joint_world_position(a)?;
        let pb = self.joint_world_position(b)?;
        Some(crate::nan::canon(pa.distance(pb)))
    }

    /// 子関節のリストを取得。
    #[must_use]
    pub fn children_of(&self, parent_idx: usize) -> Vec<usize> {
        self.joints
            .iter()
            .enumerate()
            .filter(|(_, j)| j.parent == Some(parent_idx))
            .map(|(i, _)| i)
            .collect()
    }

    /// 身長に応じたスケーリング。
    pub fn rescale(&mut self, new_height: f32) {
        let scale = new_height / self.height;
        for j in &mut self.joints {
            j.bone_length *= scale;
            j.local_position = j.local_position.scale(scale);
        }
        self.height = new_height;
        self.update_world_positions();
        // what it stores is read back through find_joint / the pub fields (ALICE-Law G4)
        let joints = core::mem::take(&mut self.joints);
        *self = Self {
            joints,
            height: self.height,
        }
        .canonical();
    }
}

/// A rotation matrix, by rows
#[derive(Debug, Clone, Copy)]
struct Rot3([Vec3k; 3]);

impl Rot3 {
    const IDENTITY: Self = Self([
        Vec3k::new(1.0, 0.0, 0.0),
        Vec3k::new(0.0, 1.0, 0.0),
        Vec3k::new(0.0, 0.0, 1.0),
    ]);

    /// `Rz(e.z) · Ry(e.y) · Rx(e.x)`
    fn from_euler(e: Vec3k) -> Self {
        let (sx, cx) = alice_det_math::sin_cos(e.x);
        let (sy, cy) = alice_det_math::sin_cos(e.y);
        let (sz, cz) = alice_det_math::sin_cos(e.z);
        let rx = Self([
            Vec3k::new(1.0, 0.0, 0.0),
            Vec3k::new(0.0, cx, -sx),
            Vec3k::new(0.0, sx, cx),
        ]);
        let ry = Self([
            Vec3k::new(cy, 0.0, sy),
            Vec3k::new(0.0, 1.0, 0.0),
            Vec3k::new(-sy, 0.0, cy),
        ]);
        let rz = Self([
            Vec3k::new(cz, -sz, 0.0),
            Vec3k::new(sz, cz, 0.0),
            Vec3k::new(0.0, 0.0, 1.0),
        ]);
        rz.mul(ry).mul(rx)
    }

    /// Column `c`: the image of the unit vector along axis `c`
    fn column(self, c: usize) -> Vec3k {
        let pick = |v: Vec3k| [v.x, v.y, v.z][c];
        Vec3k::new(pick(self.0[0]), pick(self.0[1]), pick(self.0[2]))
    }

    /// `self · v`
    fn apply(self, v: Vec3k) -> Vec3k {
        Vec3k::new(self.0[0].dot(v), self.0[1].dot(v), self.0[2].dot(v))
    }

    /// `self · other`
    fn mul(self, other: Self) -> Self {
        let c = [other.column(0), other.column(1), other.column(2)];
        Self(
            self.0
                .map(|row| Vec3k::new(row.dot(c[0]), row.dot(c[1]), row.dot(c[2]))),
        )
    }
}

// ============================================================================
// Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_humanoid() {
        let s = Skeleton::default_humanoid();
        assert_eq!(s.joint_count(), BONE_COUNT);
        assert!((s.height - 1.70).abs() < 1e-6);
    }

    #[test]
    fn with_height() {
        let s = Skeleton::with_height(1.80);
        assert!((s.height - 1.80).abs() < 1e-6);
    }

    #[test]
    fn find_joint_hips() {
        let s = Skeleton::default_humanoid();
        let hips = s.find_joint(BoneId::Hips).unwrap();
        assert_eq!(hips.id, BoneId::Hips);
        assert!(hips.parent.is_none());
    }

    #[test]
    fn find_joint_head() {
        let s = Skeleton::default_humanoid();
        let head = s.find_joint(BoneId::Head).unwrap();
        assert_eq!(head.id, BoneId::Head);
        assert!(head.parent.is_some());
    }

    #[test]
    fn world_position_hips_at_origin() {
        let s = Skeleton::default_humanoid();
        let pos = s.joint_world_position(BoneId::Hips).unwrap();
        assert!((pos.x).abs() < 1e-6);
        assert!((pos.z).abs() < 1e-6);
    }

    #[test]
    fn head_above_hips() {
        let s = Skeleton::default_humanoid();
        let hips_y = s.joint_world_position(BoneId::Hips).unwrap().y;
        let head_y = s.joint_world_position(BoneId::Head).unwrap().y;
        assert!(head_y > hips_y);
    }

    #[test]
    fn spine_hierarchy() {
        let s = Skeleton::default_humanoid();
        let spine = s.find_joint(BoneId::Spine).unwrap();
        assert_eq!(spine.parent, Some(0)); // Hips
    }

    #[test]
    fn children_of_hips() {
        let s = Skeleton::default_humanoid();
        let children = s.children_of(0);
        assert!(children.len() >= 3); // Spine, LeftUpperLeg, RightUpperLeg, ...
    }

    #[test]
    fn children_of_leaf() {
        let s = Skeleton::default_humanoid();
        // Head has no children in this model
        let children = s.children_of(4); // Head
        assert!(children.is_empty());
    }

    #[test]
    fn distance_between_joints() {
        let s = Skeleton::default_humanoid();
        let dist = s.distance_between(BoneId::Hips, BoneId::Head).unwrap();
        assert!(dist > 0.0);
    }

    #[test]
    fn set_rotation() {
        let mut s = Skeleton::default_humanoid();
        s.set_rotation(BoneId::Neck, Vec3k::new(0.1, 0.0, 0.0));
        let neck = s.find_joint(BoneId::Neck).unwrap();
        assert!((neck.local_rotation.x - 0.1).abs() < 1e-6);
    }

    #[test]
    fn reset_pose() {
        let mut s = Skeleton::default_humanoid();
        s.set_rotation(BoneId::Neck, Vec3k::new(0.5, 0.3, 0.1));
        s.reset_pose();
        let neck = s.find_joint(BoneId::Neck).unwrap();
        assert!((neck.local_rotation.x).abs() < 1e-12);
    }

    #[test]
    fn rescale() {
        let mut s = Skeleton::default_humanoid();
        s.rescale(2.0);
        assert!((s.height - 2.0).abs() < 1e-6);
        // ボーン長もスケールされる
        let spine = s.find_joint(BoneId::Spine).unwrap();
        let expected = 0.18 * (2.0 / 1.70);
        assert!((spine.bone_length - expected).abs() < 0.01);
    }

    #[test]
    fn bone_id_eq() {
        assert_eq!(BoneId::Hips, BoneId::Hips);
        assert_ne!(BoneId::Hips, BoneId::Head);
    }

    #[test]
    fn symmetric_arms() {
        let s = Skeleton::default_humanoid();
        let l = s.find_joint(BoneId::LeftUpperArm).unwrap();
        let r = s.find_joint(BoneId::RightUpperArm).unwrap();
        assert!((l.bone_length - r.bone_length).abs() < 1e-6);
    }
}
