//! Forward kinematics with rotations: closed forms for `Skeleton` after `set_rotation`.
//!
//! oracle: every expected position is a closed form written here from the inputs (the joints'
//! `local_position` offsets and the angles) and exact values of sine and cosine at 0, 90 and
//! 180 degrees, or `f64` sine and cosine of the same `f32` angle off the quarter turns; the rest positions are summed here along the parent chain, not read back from
//! the crate's forward kinematics.
//!
//! Tolerance: the angles are `f32` (`FRAC_PI_2`, `PI`), which differ from the exact angle by at
//! most half an ulp of pi (about 1.7e-7 relative), and `alice_det_math::sin_cos` is within an
//! ulp of the value at that `f32`; each world position is a sum of at most 5 products of a unit
//! rotation with an offset. So each coordinate is within `TOL_ULPS · EPSILON · S`, where `S` is
//! the sum of the absolute offsets on the way up (the scale of every term), with
//! `TOL_ULPS = 16` covering (angle error 1.5 + sin/cos 1 + one rounding per product and add,
//! at most 3 rotations deep) ulps with room. A dropped rotation or a wrong order moves a
//! coordinate by a whole bone length, millions of times this bound.
#![allow(clippy::float_cmp)]

use alice_kinematics::skeleton::{BoneId, Skeleton};
use alice_kinematics::Vec3k;
use core::f32::consts::{FRAC_PI_2, PI};

const TOL_ULPS: f32 = 16.0;

fn index(s: &Skeleton, id: BoneId) -> usize {
    s.joints
        .iter()
        .position(|j| j.id == id)
        .expect("joint present")
}

fn offset(s: &Skeleton, id: BoneId) -> Vec3k {
    s.joints[index(s, id)].local_position
}

fn at(s: &Skeleton, id: BoneId) -> Vec3k {
    s.joint_world_position(id).expect("joint present")
}

/// The rest position of joint `i`, summed here along the parent chain (root first)
fn rest_sum(s: &Skeleton, i: usize) -> Vec3k {
    let mut chain = vec![i];
    while let Some(p) = s.joints[*chain.last().unwrap()].parent {
        chain.push(p);
    }
    let mut p = Vec3k::ZERO;
    for k in chain.iter().rev() {
        let o = s.joints[*k].local_position;
        p = if *k == chain[chain.len() - 1] {
            o
        } else {
            p + o
        };
    }
    p
}

fn scale_of(s: &Skeleton, i: usize) -> f32 {
    let mut sum = 0.0_f32;
    let mut k = Some(i);
    while let Some(j) = k {
        let o = s.joints[j].local_position;
        sum += o.x.abs() + o.y.abs() + o.z.abs();
        k = s.joints[j].parent;
    }
    sum
}

/// Compares `got` with `want` coordinate by coordinate within the derived bound; returns the
/// number of coordinates compared (3)
fn close(got: Vec3k, want: Vec3k, scale: f32, what: &str) -> usize {
    let tol = TOL_ULPS * f32::EPSILON * scale;
    for (g, w, axis) in [
        (got.x, want.x, 'x'),
        (got.y, want.y, 'y'),
        (got.z, want.z, 'z'),
    ] {
        assert!(
            (g - w).abs() <= tol,
            "{what}.{axis}: got {g}, want {w}, |diff| {} > tol {tol}",
            (g - w).abs()
        );
    }
    3
}

fn chain_preconditions(s: &Skeleton) {
    // the arm is a chain LeftUpperArm -> LeftLowerArm -> LeftHand, laid along +X at rest
    assert_eq!(
        s.joints[index(s, BoneId::LeftHand)].parent,
        Some(index(s, BoneId::LeftLowerArm))
    );
    assert_eq!(
        s.joints[index(s, BoneId::LeftLowerArm)].parent,
        Some(index(s, BoneId::LeftUpperArm))
    );
    for id in [BoneId::LeftLowerArm, BoneId::LeftHand] {
        let o = offset(s, id);
        assert!(
            o.x > 0.0 && o.y == 0.0 && o.z == 0.0,
            "{id:?} offset {o:?} not along +X"
        );
    }
}

#[test]
fn the_rest_pose_is_the_sum_of_offsets_to_the_bit() {
    let s = Skeleton::default_humanoid();
    let mut compared = 0;
    for (i, j) in s.joints.iter().enumerate() {
        let want = rest_sum(&s, i);
        let got = at(&s, j.id);
        assert_eq!(
            (got.x.to_bits(), got.y.to_bits(), got.z.to_bits()),
            (want.x.to_bits(), want.y.to_bits(), want.z.to_bits()),
            "{:?}",
            j.id
        );
        compared += 1;
    }
    assert_eq!(compared, s.joints.len());
    assert!(compared > 0, "compared nothing");
}

/// A two-bone chain: bending the elbow (`LeftLowerArm`) about Z by 0, 90 and 180 degrees turns
/// the hand's offset `(L, 0, 0)` to `(L cos t, L sin t, 0)` around the elbow, and leaves the
/// elbow where it was.
#[test]
fn bending_the_elbow_turns_the_hand_around_it() {
    let mut compared = 0;
    for (t, c, sn) in [
        (0.0_f32, 1.0_f32, 0.0_f32),
        (FRAC_PI_2, 0.0, 1.0),
        (PI, -1.0, 0.0),
    ] {
        let mut s = Skeleton::default_humanoid();
        chain_preconditions(&s);
        let elbow = at(&s, BoneId::LeftLowerArm);
        let l = offset(&s, BoneId::LeftHand).x;
        s.set_rotation(BoneId::LeftLowerArm, Vec3k::new(0.0, 0.0, t));
        let scale = scale_of(&s, index(&s, BoneId::LeftHand));
        compared += close(at(&s, BoneId::LeftLowerArm), elbow, scale, "elbow");
        let want = Vec3k::new(elbow.x + l * c, elbow.y + l * sn, elbow.z);
        compared += close(
            at(&s, BoneId::LeftHand),
            want,
            scale,
            &format!("hand at {t}"),
        );
        // the bone keeps its length
        let len = at(&s, BoneId::LeftHand).distance(at(&s, BoneId::LeftLowerArm));
        assert!(
            (len - l).abs() <= TOL_ULPS * f32::EPSILON * scale,
            "length {len} vs {l}"
        );
    }
    assert_eq!(compared, 18);
}

/// A three-bone chain with a composed rotation: the upper arm turned by `Rz(90)` and the
/// forearm by `Ry(90)`. The forearm's world rotation is `Rz(90) · Ry(90)`, so the hand's offset
/// `(L2, 0, 0)` goes to `Rz(90) · (0, 0, -L2) = (0, 0, -L2)`; the other order, `Ry(90) · Rz(90)`,
/// would give `(0, L2, 0)`. The elbow's offset `(L1, 0, 0)` turns by `Rz(90)` to `(0, L1, 0)`.
#[test]
fn a_composed_rotation_is_parent_then_child() {
    let mut s = Skeleton::default_humanoid();
    chain_preconditions(&s);
    let shoulder = at(&s, BoneId::LeftUpperArm);
    let l1 = offset(&s, BoneId::LeftLowerArm).x;
    let l2 = offset(&s, BoneId::LeftHand).x;
    s.set_rotation(BoneId::LeftUpperArm, Vec3k::new(0.0, 0.0, FRAC_PI_2));
    s.set_rotation(BoneId::LeftLowerArm, Vec3k::new(0.0, FRAC_PI_2, 0.0));
    let scale = scale_of(&s, index(&s, BoneId::LeftHand));
    let elbow = Vec3k::new(shoulder.x, shoulder.y + l1, shoulder.z);
    let hand = Vec3k::new(elbow.x, elbow.y, elbow.z - l2);
    let mut compared = 0;
    compared += close(at(&s, BoneId::LeftUpperArm), shoulder, scale, "shoulder");
    compared += close(at(&s, BoneId::LeftLowerArm), elbow, scale, "elbow");
    compared += close(at(&s, BoneId::LeftHand), hand, scale, "hand");
    // the world axes of the forearm are the columns of Rz(90) · Ry(90):
    // X -> (0, 0, -1), Y -> (-1, 0, 0), Z -> (0, 1, 0) (= X x Y, right-handed)
    let axes = s
        .joint_world_axes(BoneId::LeftLowerArm)
        .expect("joint present");
    compared += close(axes[0], Vec3k::new(0.0, 0.0, -1.0), 1.0, "forearm X");
    compared += close(axes[1], Vec3k::new(-1.0, 0.0, 0.0), 1.0, "forearm Y");
    compared += close(axes[2], Vec3k::new(0.0, 1.0, 0.0), 1.0, "forearm Z");
    assert_eq!(compared, 18);
}

/// One joint with two angles: `R = Rz(90) · Rx(90)`. X first leaves `(L, 0, 0)` where it is, then
/// Z turns it to `(0, L, 0)`; the order X after Z would give `(0, 0, L)`.
#[test]
fn euler_angles_apply_x_then_y_then_z() {
    let mut s = Skeleton::default_humanoid();
    chain_preconditions(&s);
    let elbow = at(&s, BoneId::LeftLowerArm);
    let l = offset(&s, BoneId::LeftHand).x;
    s.set_rotation(BoneId::LeftLowerArm, Vec3k::new(FRAC_PI_2, 0.0, FRAC_PI_2));
    let scale = scale_of(&s, index(&s, BoneId::LeftHand));
    let want = Vec3k::new(elbow.x, elbow.y + l, elbow.z);
    assert_eq!(close(at(&s, BoneId::LeftHand), want, scale, "hand"), 3);
}

/// A rotated root: turning the hips by `Ry(90)` maps every joint `p` to
/// `hips + (z, y, -x)` of its rest offset from the hips, and leaves the hips in place.
#[test]
fn every_joint_turns_with_a_rotated_root() {
    let mut s = Skeleton::default_humanoid();
    let root = s
        .joints
        .iter()
        .position(|j| j.parent.is_none())
        .expect("root");
    let hips = rest_sum(&s, root);
    let rest: Vec<Vec3k> = (0..s.joints.len()).map(|i| rest_sum(&s, i)).collect();
    let root_id = s.joints[root].id;
    s.set_rotation(root_id, Vec3k::new(0.0, FRAC_PI_2, 0.0));
    let mut compared = 0;
    let mut moved = 0;
    for (i, j) in s.joints.iter().enumerate() {
        let d = rest[i] - hips;
        let want = Vec3k::new(hips.x + d.z, hips.y + d.y, hips.z - d.x);
        compared += close(at(&s, j.id), want, scale_of(&s, i), &format!("{:?}", j.id));
        if d.x != 0.0 || d.z != 0.0 {
            moved += 1;
        }
    }
    assert_eq!(compared, 3 * s.joints.len());
    // the scene exercises the rotation: joints off the vertical axis move
    assert!(moved >= 8, "only {moved} joints off the vertical axis");
}

/// `set_rotation` takes effect at once, and `reset_pose` returns every joint to its rest bits.
#[test]
fn set_rotation_moves_joints_and_reset_restores_the_bits() {
    let mut s = Skeleton::default_humanoid();
    let rest: Vec<(u32, u32, u32)> = s
        .joints
        .iter()
        .map(|j| {
            (
                j.world_position.x.to_bits(),
                j.world_position.y.to_bits(),
                j.world_position.z.to_bits(),
            )
        })
        .collect();
    let hand_before = at(&s, BoneId::LeftHand);
    s.set_rotation(BoneId::LeftLowerArm, Vec3k::new(0.0, 0.0, FRAC_PI_2));
    let hand_after = at(&s, BoneId::LeftHand);
    let l = offset(&s, BoneId::LeftHand).x;
    assert!(
        hand_after.distance(hand_before) > 0.5 * l,
        "set_rotation did not move the hand: {hand_before:?} -> {hand_after:?}"
    );
    s.reset_pose();
    let mut compared = 0;
    for (j, r) in s.joints.iter().zip(&rest) {
        let p = j.world_position;
        assert_eq!(
            (p.x.to_bits(), p.y.to_bits(), p.z.to_bits()),
            *r,
            "{:?}",
            j.id
        );
        compared += 1;
    }
    assert_eq!(compared, s.joints.len());
}

/// Zero rotations keep the rest bits, signed zeros included: with the root's and the left arm's
/// X offsets at `-0.0` and every angle set to zero (`+0.0` and `-0.0`), each joint's world
/// position is the translation-only sum to the bit. A product with the identity matrix would
/// turn a `-0.0` coordinate into `+0.0` (`1 · -0 + 0 · y` is `+0` for `y > 0`), so this pins the
/// path that skips the product, not only the value.
#[test]
fn zero_rotations_keep_the_rest_bits_signed_zeros_included() {
    let mut s = Skeleton::default_humanoid();
    let root = s
        .joints
        .iter()
        .position(|j| j.parent.is_none())
        .expect("root");
    let mut neg = vec![root];
    for id in [BoneId::Spine, BoneId::LeftUpperArm, BoneId::LeftLowerArm] {
        neg.push(index(&s, id));
    }
    for &i in &neg {
        s.joints[i].local_position.x = -0.0;
    }
    s.update_world_positions();
    let ids: Vec<BoneId> = s.joints.iter().map(|j| j.id).collect();
    for (k, id) in ids.iter().enumerate() {
        let zero = if k % 2 == 0 {
            Vec3k::ZERO
        } else {
            Vec3k::new(-0.0, -0.0, -0.0)
        };
        s.set_rotation(*id, zero);
    }
    let mut compared = 0;
    let mut negative_zeros = 0;
    for (i, j) in s.joints.iter().enumerate() {
        let want = rest_sum(&s, i);
        let got = at(&s, j.id);
        assert_eq!(
            (got.x.to_bits(), got.y.to_bits(), got.z.to_bits()),
            (want.x.to_bits(), want.y.to_bits(), want.z.to_bits()),
            "{:?}",
            j.id
        );
        if want.x.to_bits() == (-0.0_f32).to_bits() {
            negative_zeros += 1;
        }
        compared += 1;
    }
    assert_eq!(compared, s.joints.len());
    // the scene reaches the signed zero below the root, where the product would flip it
    assert!(
        negative_zeros >= 2,
        "only {negative_zeros} joints at x = -0.0"
    );
}

/// A root rotated about X and about Z by 90 degrees, each a right-handed closed form on the rest
/// offset `d` from the hips: `Rx(90) d = (d.x, -d.z, d.y)`, `Rz(90) d = (-d.y, d.x, d.z)`. The
/// spine is laid along +Y, so both turns move it (a sign error in either matrix sends it the
/// other way).
#[test]
fn every_joint_turns_with_a_root_rotated_about_x_and_about_z() {
    type Turn = fn(Vec3k) -> Vec3k;
    let cases: [(Vec3k, Turn, &str); 2] = [
        (
            Vec3k::new(FRAC_PI_2, 0.0, 0.0),
            |d| Vec3k::new(d.x, -d.z, d.y),
            "Rx(90)",
        ),
        (
            Vec3k::new(0.0, 0.0, FRAC_PI_2),
            |d| Vec3k::new(-d.y, d.x, d.z),
            "Rz(90)",
        ),
    ];
    let mut compared = 0;
    for (angles, turn, what) in cases {
        let mut s = Skeleton::default_humanoid();
        let root = s
            .joints
            .iter()
            .position(|j| j.parent.is_none())
            .expect("root");
        let hips = rest_sum(&s, root);
        let rest: Vec<Vec3k> = (0..s.joints.len()).map(|i| rest_sum(&s, i)).collect();
        let root_id = s.joints[root].id;
        s.set_rotation(root_id, angles);
        let mut moved = 0;
        for (i, j) in s.joints.iter().enumerate() {
            let d = rest[i] - hips;
            let t = turn(d);
            let want = Vec3k::new(hips.x + t.x, hips.y + t.y, hips.z + t.z);
            compared += close(
                at(&s, j.id),
                want,
                scale_of(&s, i),
                &format!("{what} {:?}", j.id),
            );
            if d.y != 0.0 {
                moved += 1;
            }
        }
        assert!(
            moved >= 8,
            "{what}: only {moved} joints off the hips' level"
        );
    }
    assert_eq!(compared, 2 * 3 * Skeleton::default_humanoid().joints.len());
}

/// Turns `v` about X by an angle with sine `s` and cosine `c` (right-handed), in `f64`
fn rx64(v: [f64; 3], s: f64, c: f64) -> [f64; 3] {
    [v[0], c * v[1] - s * v[2], s * v[1] + c * v[2]]
}

/// Turns `v` about Y (right-handed)
fn ry64(v: [f64; 3], s: f64, c: f64) -> [f64; 3] {
    [c * v[0] + s * v[2], v[1], -s * v[0] + c * v[2]]
}

/// Turns `v` about Z (right-handed)
fn rz64(v: [f64; 3], s: f64, c: f64) -> [f64; 3] {
    [c * v[0] - s * v[1], s * v[0] + c * v[1], v[2]]
}

/// Sine and cosine of an `f32` angle, in `f64`: an independent reference (platform libm, well
/// under an `f32` ulp off), not the crate's `alice_det_math::sin_cos`
#[expect(
    clippy::disallowed_methods,
    reason = "closed-form oracle: the expected value must come from an independent f64 reference, not from the crate under test, and its tolerance absorbs a few ulp of platform libm"
)]
fn sc(t: f32) -> (f64, f64) {
    (f64::from(t).sin(), f64::from(t).cos())
}

/// Narrows an `f64` reference value to the crate's `f32` (rounded to nearest on purpose)
#[expect(
    clippy::cast_possible_truncation,
    reason = "the reference is computed in f64 and compared with the crate's f32 output: the narrowing is the comparison's"
)]
fn narrow(v: [f64; 3]) -> Vec3k {
    Vec3k::new(v[0] as f32, v[1] as f32, v[2] as f32)
}

fn add64(p: Vec3k, d: [f64; 3]) -> Vec3k {
    narrow([
        f64::from(p.x) + d[0],
        f64::from(p.y) + d[1],
        f64::from(p.z) + d[2],
    ])
}

/// Angles off the quarter turns: at 0, 90 and 180 degrees sine and cosine are exactly 0 and ±1,
/// so every product in the rotation has one factor that is 0 or ±1 and a term with a wrong
/// factor can vanish there; at these angles every term of every product is a proper fraction
/// and shows. Here the angles are 30 and
/// 37 degrees (as `f32`), and the expected values use `f64` sine and cosine of the same `f32`
/// angle, so the angle itself carries no error; the bound is the same `TOL_ULPS` as above
/// (sin/cos within an ulp, one rounding per product and add, at most 2 rotations deep).
///
/// Cases on the arm chain `LeftUpperArm -> LeftLowerArm -> LeftHand` (offsets `(L1, 0, 0)` and
/// `(L2, 0, 0)`):
/// - the elbow bent about Z by 30 and by 37 degrees: hand = elbow + `Rz(t) (L2, 0, 0)`;
/// - composed X then Y: upper arm `Rx(a)`, forearm `Ry(b)`, hand = elbow + `Rx(a) Ry(b) (L2, 0, 0)`
///   `= (L2 cos b, L2 sin a sin b, -L2 cos a sin b)`;
/// - composed Z then Y: upper arm `Rz(a)`, forearm `Ry(b)`, elbow = shoulder + `Rz(a) (L1, 0, 0)`,
///   hand = elbow + `Rz(a) Ry(b) (L2, 0, 0)`;
/// - one joint with angles on X, Y and Z at once: hand = elbow + `Rz(c) Ry(b) Rx(a) (L2, 0, 0)`,
///   with the forearm's world axes the columns of that product.
#[test]
fn angles_off_the_quarter_turns_match_the_closed_forms() {
    type Turn = fn([f64; 3], f64, f64) -> [f64; 3];
    let alpha = 30.0_f32.to_radians();
    let beta = 37.0_f32.to_radians();
    let gamma = (-52.0_f32).to_radians();
    let (sa, ca) = sc(alpha);
    let (sb, cb) = sc(beta);
    let (s_c, c_c) = sc(gamma);
    let mut compared = 0;

    // the elbow bent about Z
    for theta in [alpha, beta] {
        let mut s = Skeleton::default_humanoid();
        chain_preconditions(&s);
        let elbow = at(&s, BoneId::LeftLowerArm);
        let l2 = f64::from(offset(&s, BoneId::LeftHand).x);
        s.set_rotation(BoneId::LeftLowerArm, Vec3k::new(0.0, 0.0, theta));
        let scale = scale_of(&s, index(&s, BoneId::LeftHand));
        let (st, ct) = sc(theta);
        let want = add64(elbow, rz64([l2, 0.0, 0.0], st, ct));
        compared += close(at(&s, BoneId::LeftLowerArm), elbow, scale, "elbow");
        compared += close(
            at(&s, BoneId::LeftHand),
            want,
            scale,
            &format!("hand at {theta}"),
        );
    }

    // composed: parent about X or Z, child about Y
    let parents: [(Vec3k, Turn, &str); 2] = [
        (Vec3k::new(alpha, 0.0, 0.0), rx64, "Rx(alpha) Ry(beta)"),
        (Vec3k::new(0.0, 0.0, alpha), rz64, "Rz(alpha) Ry(beta)"),
    ];
    for (parent, turn, what) in parents {
        let mut s = Skeleton::default_humanoid();
        chain_preconditions(&s);
        let shoulder = at(&s, BoneId::LeftUpperArm);
        let l1 = f64::from(offset(&s, BoneId::LeftLowerArm).x);
        let l2 = f64::from(offset(&s, BoneId::LeftHand).x);
        s.set_rotation(BoneId::LeftUpperArm, parent);
        s.set_rotation(BoneId::LeftLowerArm, Vec3k::new(0.0, beta, 0.0));
        let scale = scale_of(&s, index(&s, BoneId::LeftHand));
        let elbow = turn([l1, 0.0, 0.0], sa, ca);
        let hand = turn(ry64([l2, 0.0, 0.0], sb, cb), sa, ca);
        let elbow_w = add64(shoulder, elbow);
        let hand_w = add64(
            shoulder,
            [elbow[0] + hand[0], elbow[1] + hand[1], elbow[2] + hand[2]],
        );
        compared += close(at(&s, BoneId::LeftLowerArm), elbow_w, scale, what);
        compared += close(at(&s, BoneId::LeftHand), hand_w, scale, what);
        // every coordinate of the hand's offset is off 0 and off ±L2 (the case is generic)
        for (k, h) in hand.iter().enumerate() {
            assert!(
                h.abs() > 0.1 * l2 && h.abs() < 0.95 * l2,
                "{what}: offset[{k}] = {h} not generic"
            );
        }
    }

    // one joint with all three angles
    let mut s = Skeleton::default_humanoid();
    chain_preconditions(&s);
    let elbow = at(&s, BoneId::LeftLowerArm);
    let l2 = f64::from(offset(&s, BoneId::LeftHand).x);
    s.set_rotation(BoneId::LeftLowerArm, Vec3k::new(alpha, beta, gamma));
    let scale = scale_of(&s, index(&s, BoneId::LeftHand));
    let rot = |v: [f64; 3]| rz64(ry64(rx64(v, sa, ca), sb, cb), s_c, c_c);
    compared += close(
        at(&s, BoneId::LeftHand),
        add64(elbow, rot([l2, 0.0, 0.0])),
        scale,
        "hand Rz Ry Rx",
    );
    let axes = s
        .joint_world_axes(BoneId::LeftLowerArm)
        .expect("joint present");
    for (k, unit) in [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
        .into_iter()
        .enumerate()
    {
        let col = rot(unit);
        compared += close(axes[k], narrow(col), 1.0, &format!("forearm axis {k}"));
    }
    assert_eq!(compared, 4 * 3 + 4 * 3 + 3 + 3 * 3);
}
