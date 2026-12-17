"""Courtyard-wind drone simulator (RotorPy quadrotor + SE3 controller) with a hook for a learned feed-forward."""
import numpy as np
from scipy.spatial.transform import Rotation
from rotorpy.vehicles.multirotor import Multirotor
from rotorpy.vehicles.hummingbird_params import quad_params
from rotorpy.controllers.quadrotor_control import SE3Control

DT = 0.01          # physics + controller step (100 Hz)
QUERY_DT = 0.1     # the model is queried / residual rows are logged at 10 Hz
G = 9.81


class CourtyardWind:
    """Static wind map: a steady breeze plus a few narrow jets (gaps between buildings). The drone does not know it."""
    def __init__(self, seed=0, n_jets=4, strength=7.0, box=(6.5, 4.0)):
        r = np.random.default_rng(seed)
        self.base = np.array([r.uniform(-1.5, 1.5), r.uniform(-1.5, 1.5), 0.0])
        self.c = np.c_[r.uniform(-box[0], box[0], n_jets), r.uniform(-box[1], box[1], n_jets)]
        self.s = r.uniform(1.3, 2.0, n_jets)
        ang = r.uniform(0, 2 * np.pi, n_jets)
        mag = r.uniform(0.7, 1.0, n_jets) * strength
        self.v = np.c_[mag * np.cos(ang), mag * np.sin(ang), r.uniform(-1.0, 1.0, n_jets)]

    def update(self, t, pos):
        d2 = ((pos[None, :2] - self.c) ** 2).sum(1)
        w = np.exp(-d2 / (2 * self.s ** 2))
        return self.base + (w[:, None] * self.v).sum(0)


class Figure8:
    """Smooth figure-8 over the courtyard, one lap every `period` seconds, flat outputs for the SE3 controller."""
    def __init__(self, A=6.0, B=3.5, z0=2.0, period=16.0, zamp=0.3):
        self.A, self.B, self.z0, self.zamp, self.w = A, B, z0, zamp, 2 * np.pi / period

    def update(self, t):
        w, A, B, za = self.w, self.A, self.B, self.zamp
        s1, c1, s2, c2 = np.sin(w * t), np.cos(w * t), np.sin(2 * w * t), np.cos(2 * w * t)
        x = np.array([A * s1, B * s2, self.z0 + za * s1])
        v = np.array([A * w * c1, 2 * B * w * c2, za * w * c1])
        a = np.array([-A * w**2 * s1, -4 * B * w**2 * s2, -za * w**2 * s1])
        j = np.array([-A * w**3 * c1, -8 * B * w**3 * c2, -za * w**3 * c1])
        sn = np.array([A * w**4 * s1, 16 * B * w**4 * s2, za * w**4 * s1])
        return dict(x=x, x_dot=v, x_ddot=a, x_dddot=j, x_ddddot=sn, yaw=0.0, yaw_dot=0.0, yaw_ddot=0.0)


def nominal_accel(state, k_eta, mass):
    """Acceleration the drone *expects* from its own motors (thrust along body z + gravity), no wind model."""
    R = Rotation.from_quat(state['q']).as_matrix()
    T = k_eta * np.sum(state['rotor_speeds'] ** 2)
    return np.array([0, 0, -G]) + (T / mass) * R[:, 2]


def features(pos, vel, last_d=None):
    return np.r_[pos, vel] if last_d is None else np.r_[pos, vel, last_d]


def run_episode(predictor, wind, traj, laps=5, seed=0, record_video=False, refit_every=3.0, vel_noise=0.01, clip=6.0):
    """Fly `laps` laps. `predictor` has .fit(X, Y) and .predict(X) -> (n,3) residual accelerations (or is None).
    Returns dict of logs. Residual row = measured acceleration minus what the motors alone would give."""
    rng = np.random.default_rng(seed)
    veh = Multirotor(quad_params, initial_state={'x': traj.update(0)['x'], 'v': traj.update(0)['x_dot'], 'q': np.array([0, 0, 0, 1.]),
                                                  'w': np.zeros(3), 'wind': np.zeros(3), 'rotor_speeds': np.ones(4) * 790.}, control_abstraction='cmd_motor_speeds')
    ctl = SE3Control(quad_params)
    k_eta, mass = quad_params['k_eta'], quad_params['mass']
    T_end = laps * (2 * np.pi / traj.w)
    n = int(round(T_end / DT))
    state = veh.initial_state
    t = 0.0
    pos_log, ref_log, wind_log, fftrace, t_log = [], [], [], [], []
    rows_X, rows_Y, rows_t = [], [], []
    a_nom_buf, v_buf, win_start = [], [], 0
    d_hat = np.zeros(3)
    hist = getattr(predictor, 'hist', False)
    last_d = np.zeros(3)
    prev_d = np.zeros(3)
    dob = np.zeros(3)   # every learner warm-starts on a plain disturbance observer until its first fit
    next_q, next_fit = 0.0, 2.0
    fitted = False
    fit_time, pred_time, n_pred = 0.0, 0.0, 0
    import time as _t
    for k in range(n):
        flat = traj.update(t)
        flat_cmd = dict(flat)
        flat_cmd['x_ddot'] = flat['x_ddot'] - d_hat      # feed-forward: cancel the predicted wind acceleration
        ctrl = ctl.update(t, state, flat_cmd)
        state['wind'] = wind.update(t, state['x'])
        pos_log.append(state['x'].copy()); ref_log.append(flat['x'].copy()); wind_log.append(state['wind'].copy()); t_log.append(t)
        fftrace.append(d_hat.copy())
        a_nom_buf.append(nominal_accel(state, k_eta, mass))
        if k % int(round(QUERY_DT / DT)) == 0 and k > 0:
            vn = state['v'] + rng.normal(0, vel_noise, 3)
            if v_buf:
                a_meas = (vn - v_buf[0]) / QUERY_DT
                d_meas = a_meas - np.mean(a_nom_buf[-int(round(QUERY_DT / DT)) - 1:-1], axis=0)
                rows_X.append(features(pos_prev, v_prev, prev_d if hist else None)); rows_Y.append(d_meas); rows_t.append(t); prev_d = d_meas; dob = 0.6 * dob + 0.4 * d_meas
            v_buf = [vn]; pos_prev, v_prev = state['x'].copy(), vn.copy()
            # refit on everything seen so far (periodically), then query the model at the current state
            if predictor is not None:
                if t >= next_fit and len(rows_X) >= 20:
                    t0 = _t.time(); predictor.fit(np.array(rows_X), np.array(rows_Y), rows_t); fit_time += _t.time() - t0
                    fitted = True; next_fit = t + refit_every
                if predictor is not None and not fitted and not predictor.online:
                    d_hat = np.clip(dob, -clip, clip)
                if predictor is not None and (fitted or predictor.online):
                    t0 = _t.time(); d_hat = np.clip(predictor.predict(features(state['x'], vn, prev_d if hist else None)[None], np.array(rows_Y)[-1:] if rows_Y else None)[0], -clip, clip)
                    pred_time += _t.time() - t0; n_pred += 1
        state = veh.step(state, ctrl, DT)
        t += DT
    pos, ref = np.array(pos_log), np.array(ref_log)
    return dict(t=np.array(t_log), pos=pos, ref=ref, wind=np.array(wind_log), ff=np.array(fftrace), X=np.array(rows_X), Y=np.array(rows_Y),
                err=np.linalg.norm(pos - ref, axis=1), fit_time=fit_time, pred_time=pred_time, n_pred=n_pred, lap_T=2 * np.pi / traj.w)
