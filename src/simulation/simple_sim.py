# -*- coding: utf-8 -*-
"""
Created on Tue May 19 14:47:35 2026

@author: Shaimaa ElBaklish
"""
import sys
import numpy as np
import matplotlib.pyplot as plt

# dt = 0.1
# Tprec_0 = 0; Tprec_1 = 10;
# s_f = 40; v_f = 20;
# w = 5; v_ = 18;

# T_0 = Tprec_0 + s_f/v_f
# T_1 = Tprec_1 + s_f/(w+v_f)

# s_ = s_f - s_f * (v_f-v_)/(w+v_f)

# t_between = np.arange(Tprec_1, T_1, dt)
# s_between = s_f - (v_f - v_)*(t_between - Tprec_1)

# # Stationary conditions before Tprec_1
# density_1 = 1/s_f * 1000.0
# flow_1 = v_f/s_f * 3600.0
# speed_1 = flow_1 / density_1

# # Stationary conditions after T_1
# density_2 = 1/s_ * 1000.0
# flow_2 = v_/s_ * 3600.0
# speed_2 = flow_2 / density_2


# # Non-stationary conditions between Tprec_1 and T_1
# At_between = np.zeros_like(t_between)
# for i in range(len(t_between)):
#     t = t_between[i]
#     if t == Tprec_1:
#         l1 = s_f
#     else:
#         l1 = s_f - (v_f - v_)*(t - Tprec_1)
#     if t == T_1 - dt:
#         l2 = s_
#     else:
#         l2 = s_f - (v_f - v_)*(t+dt - Tprec_1)
#     At_between[i] = 0.5*dt*(l1+l2)
# TTD_between = v_f * dt
# TTT_between = dt
# density_between = TTT_between / At_between * 1000.0
# flow_between = TTD_between / At_between * 3600.0
# speed_between = flow_between / density_between

# # FD
# v_f = 20; w = 5;
# k_j = 180
# kappa = np.linspace(0, 180, 50)
# q = np.minimum(v_f*3.6*kappa, w*3.6*(k_j - kappa))


# plt.figure()
# plt.scatter(density_1, flow_1, color='blue', label='Before $T_1^{N-1}$')
# plt.scatter(density_2, flow_2, color='green', label='After $T_1^N$')
# plt.scatter(density_between, flow_between, color='red', label='Between $T_1^{N-1}$ and $T_1^N$')
# plt.plot(density_between, flow_between, color='red')
# plt.plot(kappa, q, label='FD', color='black', linestyle='dashed')
# plt.legend()
# plt.show()

# sys.exit(1)

# FD
v_f = 20; w = 5;
k_j = 180
kappa = np.linspace(0, 180, 50)
q = np.minimum(v_f*3.6*kappa, w*3.6*(k_j - kappa))

# Simulate Preceding Vehicle
dt = 0.1
Tprec_0 = 0; Tprec_1 = 10; Tprec_2 = 12.0; Tprec_3 = 14.0; Tprec_4 = 16.0;
v_0 = v_f; v_1 = v_f - 2; v_2 = v_f + 2;
s_0 = 2*v_0; 
s_1 = s_0 - s_0 * (v_0-v_1)/(w+v_0)
s_2 = s_0 - s_0 * (v_0-v_2)/(w+v_0)

T_0 = Tprec_0 + s_0/v_0
T_1 = Tprec_1 + s_0/(w+v_0)
T_2 = Tprec_2 + s_1/(w+v_1)
T_3 = Tprec_3 + s_0/(w+v_0)
T_4 = Tprec_4 + s_2/(w+v_2)

times = np.arange(0, T_4+5, dt)
dt_accel = 2
v_prec = v_0 * np.ones_like(times)
x_prec = np.zeros_like(times)
for i in range(len(times)-1):
    if times[i] < Tprec_1 - 0.5*dt_accel:
        accel = 0
    elif times[i] < Tprec_1 + 0.5*dt_accel:
        accel = (v_1 - v_0) / dt_accel
    elif times[i] < Tprec_2 - 0.5*dt_accel:
        accel = 0
    elif times[i] < Tprec_2 + 0.5*dt_accel:
        accel = (v_0 - v_1) / dt_accel
    elif times[i] < Tprec_3 - 0.5*dt_accel:
        accel = 0
    elif times[i] < Tprec_3 + 0.5*dt_accel:
        accel = (v_2 - v_0) / dt_accel
    elif times[i] < Tprec_4 - 0.5*dt_accel:
        accel = 0
    elif times[i] < Tprec_4 + 0.5*dt_accel:
        accel = (v_0 - v_2) / dt_accel
    else:
        accel = 0
        
    v_prec[i+1] = v_prec[i] + accel * dt
    x_prec[i+1] = x_prec[i] + v_prec[i] * dt


# Simulate Ego Vehicle
v_ego = v_f * np.ones_like(times)
x_ego = np.zeros_like(times) - s_0
for i in range(len(times)-1):
    if times[i] < T_1 - 0.5*dt_accel:
        accel = 0
    elif times[i] < T_1 + 0.5*dt_accel:
        accel = (v_1 - v_0) / dt_accel
    elif times[i] < T_2 - 0.5*dt_accel:
        accel = 0
    elif times[i] < T_2 + 0.5*dt_accel:
        accel = (v_0 - v_1) / dt_accel
    elif times[i] < T_3 - 0.5*dt_accel:
        accel = 0
    elif times[i] < T_3 + 0.5*dt_accel:
        accel = (v_2 - v_0) / dt_accel
    elif times[i] < T_4 - 0.5*dt_accel:
        accel = 0
    elif times[i] < T_4 + 0.5*dt_accel:
        accel = (v_0 - v_2) / dt_accel
    else:
        accel = 0
        
    v_ego[i+1] = v_ego[i] + accel * dt
    x_ego[i+1] = x_ego[i] + v_ego[i] * dt
    

# Apply PFD
l_t = np.zeros(shape=(len(times)-1, 2))
A_t = np.zeros(shape=(len(times)-1,))
TTD_t = np.zeros_like(A_t)
TTT_t = dt * np.ones_like(A_t)
for i in range(len(times)-1):
    l1 = x_prec[i] - x_ego[i]
    l2 = x_prec[i+1] - x_ego[i+1]
    l_t[i, 0] = l1; l_t[i, 1] = l2
    A_t[i] = 0.5*dt*(l1+l2)
    TTD_t[i] = x_ego[i+1] - x_ego[i]
density_t = TTT_t / A_t * 1000.0
flow_t = TTD_t / A_t * 3600.0
speed_t = flow_t / density_t

fig, axs = plt.subplots(1, 2)
axs[0].plot(times, x_prec, label='N-1')
axs[0].plot(times, x_ego, label='N')
axs[0].set(xlabel='Time', ylabel='Position')
axs[1].plot(times, v_prec, label='N-1')
axs[1].plot(times, v_ego, label='N')
axs[1].set(xlabel='Time', ylabel='Velocity')
axs[1].legend()


plt.figure()
# times_t = times[:-1]
# mask = (times_t >= Tprec_1 + 0.5*dt_accel) & (times_t <= T_1 + 0.5*dt_accel)
# plt.scatter(density_t[mask], flow_t[mask], color='red', label='PFD 1', s=10)
# mask = (times_t >= Tprec_2 + 0.5*dt_accel) & (times_t <= T_2 + 0.5*dt_accel)
# plt.scatter(density_t[mask], flow_t[mask], color='blue', label='PFD 2', s=10)
# mask = (times_t >= Tprec_3 + 0.5*dt_accel) & (times_t <= T_3 + 0.5*dt_accel)
# plt.scatter(density_t[mask], flow_t[mask], color='green', label='PFD 3', s=10)
# mask = (times_t >= Tprec_4 + 0.5*dt_accel) & (times_t <= T_4 + 0.5*dt_accel)
# plt.scatter(density_t[mask], flow_t[mask], color='brown', label='PFD 4', s=10)

accel_t = np.diff(v_ego) / dt
mask = (accel_t == 0)
plt.scatter(density_t[mask], flow_t[mask], color='cyan', label='Zero Accel', s=10)
mask = (accel_t > 0)
plt.scatter(density_t[mask], flow_t[mask], color='magenta', label='Pos. Accel', s=10)
mask = (accel_t < 0)
plt.scatter(density_t[mask], flow_t[mask], color='yellow', label='Neg. Accel', s=10)

plt.plot(kappa, q, label='FD', color='black', linestyle='dashed')
plt.legend()
plt.show()
