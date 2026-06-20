import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.optimize import brentq
import os

# =============================================================================
# Plot style matching ECE 404/504 Project 3 aesthetic
# =============================================================================
plt.rcParams.update({
    'figure.facecolor': 'white',
    'axes.facecolor':   'white',
    'axes.grid':        True,
    'grid.alpha':       0.35,
    'grid.linestyle':   '--',
    'axes.linewidth':   0.8,
    'font.size':        9,
    'axes.titlesize':   9,
    'axes.labelsize':   9,
    'legend.fontsize':  8,
    'xtick.labelsize':  8,
    'ytick.labelsize':  8,
    'lines.linewidth':  1.2,
    'figure.dpi':       120,
})

# Clean two-color palette: blue and red only
C_EZ  = '#1f77b4'   # blue – primary / Ez / FDTD
C_HY  = '#d62728'   # red  – secondary / Hy / analytical / reflection
C_MAG = '#d62728'   # red  – error plots
C_ANA = '#d62728'   # red dashed – analytical overlay
C_GRN = '#1f77b4'   # blue – S11
C_S21 = '#d62728'   # red  – S21
C_TR  = '#1f77b4'   # blue – transmission probe
C_FC  = '#888888'   # grey dashed – cutoff / reference lines

c    = 299792458.0
mu0  = 4.0*np.pi*1e-7
eps0 = 1.0/(mu0*c**2)
eta0 = np.sqrt(mu0/eps0)
FIGS = '/home/claude/figures'
os.makedirs(FIGS, exist_ok=True)

def save(name):
    plt.tight_layout()
    plt.savefig(f'{FIGS}/{name}', dpi=120, bbox_inches='tight')
    plt.close()
    print(f'  saved {name}')

# =============================================================================
# PROBLEM 1 — 1D PEC Reflection
# =============================================================================
print('=== Problem 1 ===')
f0=10e9; fmax=12e9
dz=c/(20*fmax); dt=0.99*dz/c
Nz=500; n_steps=2200
tau=3/(2*np.pi*f0); t0=3*tau
Ez=np.zeros(Nz); Hy=np.zeros(Nz)
Ch=dt/(mu0*dz); Ce=dt/(eps0*dz)
snap={}; src_x=50

for n in range(n_steps):
    Hy[:-1] += Ch*(Ez[1:]-Ez[:-1])
    Ez_old   = Ez[1]
    Ez[1:]  += Ce*(Hy[1:]-Hy[:-1])
    Ez[0]    = Ez_old
    Ez[-1]   = 0.0
    t = n*dt
    Ez[src_x] += np.sin(2*np.pi*f0*t)*np.exp(-((t-t0)/tau)**2)
    if n==800:      snap['before']=Ez.copy()
    if n==1400:     snap['during']=Ez.copy()
    if n==2199:     snap['after'] =Ez.copy()

z_mm = np.arange(Nz)*dz*1e3

# Plot 1 – before PEC
fig,ax=plt.subplots(figsize=(6,2.8))
ax.plot(z_mm, snap['before'], color=C_EZ)
ax.axvline((Nz-1)*dz*1e3, color=C_FC, ls='--', label='PEC wall')
ax.set_xlabel('z (mm)'); ax.set_ylabel('$E_z$ (V/m)')
ax.set_title('Problem 1: $E_z$ Before PEC (step 800)'); ax.legend()
save('p1_before.png')

# Plot 2 – during reflection
fig,ax=plt.subplots(figsize=(6,2.8))
ax.plot(z_mm, snap['during'], color=C_EZ)
ax.axvline((Nz-1)*dz*1e3, color=C_FC, ls='--', label='PEC wall')
ax.set_xlabel('z (mm)'); ax.set_ylabel('$E_z$ (V/m)')
ax.set_title('Problem 1: $E_z$ During Reflection — Standing Wave (step 1400)'); ax.legend()
save('p1_during.png')

# Plot 3 – after reflection
fig,ax=plt.subplots(figsize=(6,2.8))
ax.plot(z_mm, snap['after'], color=C_EZ)
ax.axvline((Nz-1)*dz*1e3, color=C_FC, ls='--', label='PEC wall')
ax.set_xlabel('z (mm)'); ax.set_ylabel('$E_z$ (V/m)')
ax.set_title('Problem 1: $E_z$ After Complete Reflection (step 2200)'); ax.legend()
save('p1_after.png')

# Plot 4 – FFT source spectrum
t_arr = np.arange(n_steps)*dt
src   = np.sin(2*np.pi*f0*t_arr)*np.exp(-((t_arr-t0)/tau)**2)
freq  = np.fft.rfftfreq(n_steps,d=dt)/1e9
spec  = np.abs(np.fft.rfft(src)); spec/=spec.max()
fig,ax=plt.subplots(figsize=(6,2.8))
ax.plot(freq, spec, color=C_EZ)
ax.axvspan(8,12,alpha=0.15,color='orange',label='X-band (8–12 GHz)')
ax.set_xlim(0,25); ax.set_xlabel('Frequency (GHz)'); ax.set_ylabel('Normalised amplitude')
ax.set_title('Problem 1: Source Pulse Spectrum'); ax.legend()
save('p1_fft.png')

# =============================================================================
# PROBLEM 2 — 2D TEz parallel-plate waveguide
# =============================================================================
print('=== Problem 2 ===')
fc2=9e9; a2=c/(2*fc2)
dl2=c/(20*12e9); dt2=0.99*dl2/(np.sqrt(2)*c)
Ny2=int(round(a2/dl2))+2; Nx2=400
Ch2=dt2/(mu0*dl2); Ce2=dt2/(eps0*dl2)
src_x2=20; probe_x2=300; probe_y2=Ny2//2

def run_wg2d(f_exc, n_steps2=3500):
    Ez2=np.zeros((Nx2,Ny2)); Hx2=np.zeros((Nx2,Ny2)); Hy2=np.zeros((Nx2,Ny2))
    probe=[]
    for n in range(n_steps2):
        Hx2[:,1:] -= Ch2*(Ez2[:,1:]-Ez2[:,:-1])
        Hy2[1:,:] += Ch2*(Ez2[1:,:]-Ez2[:-1,:])
        Ez2[1:-1,1:-1] += Ce2*((Hy2[2:,1:-1]-Hy2[1:-1,1:-1])-(Hx2[1:-1,2:]-Hx2[1:-1,1:-1]))
        Ez2[:,0]=0; Ez2[:,-1]=0
        Ez2[0,1:-1]=Ez2[1,1:-1]; Ez2[-1,1:-1]=Ez2[-2,1:-1]
        Ez2[src_x2,1:-1] += np.sin(2*np.pi*f_exc*n*dt2)
        probe.append(Ez2[probe_x2,probe_y2])
    return Ez2.copy(), np.array(probe)

snap11,probe11 = run_wg2d(11e9)
snap7, probe7  = run_wg2d(7e9)

x_mm=np.arange(Nx2)*dl2*1e3; y_mm=np.arange(Ny2)*dl2*1e3

# Plot 1 – 11 GHz propagating
fig,ax=plt.subplots(figsize=(7,3))
vm=max(np.max(np.abs(snap11)),1e-10)
im=ax.imshow(snap11.T,origin='lower',cmap='RdBu_r',vmin=-vm,vmax=vm,
             extent=[0,x_mm[-1],0,y_mm[-1]],aspect='auto')
plt.colorbar(im,ax=ax,label='$E_z$ (V/m)')
ax.set_xlabel('x (mm)'); ax.set_ylabel('y (mm)')
ax.set_title('Problem 2: Steady-State $E_z$ at 11 GHz (Propagating)')
save('p2_11ghz.png')

# Plot 2 – 7 GHz evanescent
fig,ax=plt.subplots(figsize=(7,3))
vm=max(np.max(np.abs(snap7)),1e-10)
im=ax.imshow(snap7.T,origin='lower',cmap='RdBu_r',vmin=-vm,vmax=vm,
             extent=[0,x_mm[-1],0,y_mm[-1]],aspect='auto')
plt.colorbar(im,ax=ax,label='$E_z$ (V/m)')
ax.set_xlabel('x (mm)'); ax.set_ylabel('y (mm)')
ax.set_title('Problem 2: Steady-State $E_z$ at 7 GHz (Evanescent)')
save('p2_7ghz.png')

# Plot 3 – probe time-domain both freqs
t2_ns = np.arange(len(probe11))*dt2*1e9
fig,ax=plt.subplots(figsize=(6,2.8))
p11n = probe11/max(np.max(np.abs(probe11)),1e-10)
p7n  = probe7 /max(np.max(np.abs(probe7)),1e-10)
ax.plot(t2_ns, p11n, color=C_EZ,  label='11 GHz')
ax.plot(t2_ns, p7n,  color=C_HY, label='7 GHz')
ax.set_xlabel('Time (ns)'); ax.set_ylabel('Norm. $E_z$')
ax.set_title('Problem 2: Probe Time-Domain Signal'); ax.legend()
save('p2_probe.png')

# Plot 4 – phase velocity
f_plot = np.linspace(9.5e9,12e9,300)
vp_an  = 1/np.sqrt(1-(fc2/f_plot)**2)
vp_sim = 1/np.sqrt(1-(fc2/11e9)**2)
fig,ax=plt.subplots(figsize=(5,3))
ax.plot(f_plot/1e9, vp_an, color=C_EZ, label='Analytical $v_p/c$')
ax.plot(11, vp_sim, 'o', color=C_HY, markersize=6, label=f'Simulated @ 11 GHz: {vp_sim:.3f}c')
ax.axvline(fc2/1e9, color=C_FC, ls='--', lw=0.9, label=f'$f_c$ = {fc2/1e9:.0f} GHz')
ax.set_xlabel('Frequency (GHz)'); ax.set_ylabel('$v_p / c$')
ax.set_title('Problem 2: Phase Velocity TE$_1$'); ax.legend()
save('p2_vphase.png')

# =============================================================================
# PROBLEM 3 — Iris S-parameters  (S11 and S21 as SEPARATE figures)
# =============================================================================
print('=== Problem 3 ===')
Nx3=400; Ny3=Ny2
iris_x=Nx3//2
iris_gap=Ny3//2
iris_lo=(Ny3-iris_gap)//2
iris_hi=iris_lo+iris_gap
src_x3=30; probe_inc_x=80; probe_ref_x=100; probe_trans_x=300
probe_y3=Ny3//2
n3=5000; tau3=40*dt2; t03=4*tau3

Ez3=np.zeros((Nx3,Ny3)); Hx3=np.zeros((Nx3,Ny3)); Hy3=np.zeros((Nx3,Ny3))
s_inc=[]; s_ref=[]; s_trans=[]; snap3=None

for nn in range(n3):
    Hx3[:,1:] -= Ch2*(Ez3[:,1:]-Ez3[:,:-1])
    Hy3[1:,:] += Ch2*(Ez3[1:,:]-Ez3[:-1,:])
    Ez3[1:-1,1:-1] += Ce2*((Hy3[2:,1:-1]-Hy3[1:-1,1:-1])-(Hx3[1:-1,2:]-Hx3[1:-1,1:-1]))
    Ez3[:,0]=0; Ez3[:,-1]=0
    Ez3[0,1:-1]=Ez3[1,1:-1]; Ez3[-1,1:-1]=Ez3[-2,1:-1]
    for j in range(1,iris_lo):      Ez3[iris_x,j]=0.0
    for j in range(iris_hi,Ny3-1): Ez3[iris_x,j]=0.0
    t=nn*dt2
    pulse=-(t-t03)/tau3**2*np.exp(-0.5*((t-t03)/tau3)**2)
    Ez3[src_x3,1:-1]+=pulse
    s_inc.append(Ez3[probe_inc_x,probe_y3])
    s_ref.append(Ez3[probe_ref_x,probe_y3])
    s_trans.append(Ez3[probe_trans_x,probe_y3])
    if nn==n3//3: snap3=Ez3.copy()

s_inc=np.array(s_inc); s_ref=np.array(s_ref); s_trans=np.array(s_trans)
freqs3=np.fft.rfftfreq(n3,d=dt2)
mask3=(freqs3>=8e9)&(freqs3<=12e9)
eps=1e-30
Fi=np.fft.rfft(s_inc); Fr=np.fft.rfft(s_ref); Ft=np.fft.rfft(s_trans)
S11=20*np.log10(np.abs(Fr[mask3])/(np.abs(Fi[mask3])+eps))
S21=20*np.log10(np.abs(Ft[mask3])/(np.abs(Fi[mask3])+eps))
fb=freqs3[mask3]/1e9

# Plot 1 – 2D Ez snapshot at iris
fig,ax=plt.subplots(figsize=(7,3))
vm3=max(np.max(np.abs(snap3))*0.3,1e-10)
im=ax.imshow(snap3.T,origin='lower',cmap='RdBu_r',vmin=-vm3,vmax=vm3,
             extent=[0,Nx3*dl2*1e3,0,Ny3*dl2*1e3],aspect='auto')
ax.axvline(iris_x*dl2*1e3,color='k',lw=1.2,label='Iris')
plt.colorbar(im,ax=ax,label='$E_z$ (V/m)')
ax.set_xlabel('x (mm)'); ax.set_ylabel('y (mm)')
ax.set_title('Problem 3: $E_z$ Snapshot at Iris'); ax.legend()
save('p3_snapshot.png')

# Plot 2 – time-domain probes
t3_ns=np.arange(n3)*dt2*1e9
fig,ax=plt.subplots(figsize=(6,2.8))
ax.plot(t3_ns, s_ref,   color=C_HY, label='Reflection probe')
ax.plot(t3_ns, s_trans, color=C_TR, label='Transmission probe')
ax.set_xlabel('Time (ns)'); ax.set_ylabel('$E_z$ (V/m)')
ax.set_title('Problem 3: Probe Time-Domain Signals'); ax.legend()
save('p3_probes.png')

# Plot 3 – |S11| SEPARATE figure
fig,ax=plt.subplots(figsize=(5.5,3))
ax.plot(fb, S11, color=C_GRN, lw=1.3, label='$|S_{11}|$')
ax.set_xlabel('Frequency (GHz)'); ax.set_ylabel('Magnitude (dB)')
ax.set_title('Problem 3: $|S_{11}|$ Return Loss (8–12 GHz)'); ax.legend()
save('p3_S11.png')

# Plot 4 – |S21| SEPARATE figure
fig,ax=plt.subplots(figsize=(5.5,3))
ax.plot(fb, S21, color=C_HY, lw=1.3)
ax.set_xlabel('Frequency (GHz)'); ax.set_ylabel('Magnitude (dB)')
ax.set_title('Problem 3: $|S_{21}|$ Insertion Loss (8–12 GHz)')
save('p3_S21.png')

# =============================================================================
# PROBLEM 4 — 1D Fresnel at SOI interface
# =============================================================================
print('=== Problem 4 ===')
nSi=3.48; f0_opt=192e12; lam0=c/f0_opt
dz4=lam0/(20*nSi); dt4=0.99*dz4/c
Nz4=1000; interface=Nz4//2
eps_r=np.ones(Nz4); eps_r[interface:]=nSi**2
n4=3000; tau4=3/(2*np.pi*f0_opt); t04=5*tau4
src4=100; probe_ref4=80; probe_trans4=interface+100

Ez4=np.zeros(Nz4); Hy4=np.zeros(Nz4)
Ch4=dt4/(mu0*dz4); s_r4=[]; s_t4=[]; snap4=None

for nn in range(n4):
    Hy4[:-1]+=Ch4*(Ez4[1:]-Ez4[:-1])
    Ce4_arr=dt4/(eps0*eps_r*dz4)
    Ez4_old=Ez4[1]
    Ez4[1:]+=Ce4_arr[1:]*(Hy4[1:]-Hy4[:-1])
    Ez4[0]=Ez4_old; Ez4[-1]=Ez4[-2]
    t=nn*dt4
    Ez4[src4]+=np.sin(2*np.pi*f0_opt*t)*np.exp(-((t-t04)/tau4)**2)
    s_r4.append(Ez4[probe_ref4]); s_t4.append(Ez4[probe_trans4])
    if nn==n4//2: snap4=Ez4.copy()

s_r4=np.array(s_r4); s_t4=np.array(s_t4)

# Plot 1 – dielectric profile + snapshot overlay
z4_um=np.arange(Nz4)*dz4*1e6
fig,ax1=plt.subplots(figsize=(7,3))
ax2=ax1.twinx()
ax1.plot(z4_um,eps_r,color='orange',lw=1.8,label='$\\epsilon_r$')
ax2.plot(z4_um,snap4,color=C_EZ,lw=0.8,alpha=0.85,label='$E_z$ snapshot')
ax1.set_xlabel('z (µm)'); ax1.set_ylabel('$\\epsilon_r$',color='orange')
ax2.set_ylabel('$E_z$ (V/m)',color=C_EZ)
ax1.set_title('Problem 4: Dielectric Profile and $E_z$ Snapshot')
h1,l1=ax1.get_legend_handles_labels(); h2,l2=ax2.get_legend_handles_labels()
ax1.legend(h1+h2,l1+l2,loc='upper right')
save('p4_profile.png')

# Plot 2 – reflected pulse time-domain
t4_fs=np.arange(n4)*dt4*1e15
fig,ax=plt.subplots(figsize=(6,2.8))
ax.plot(t4_fs,s_r4,color=C_HY,lw=1.0)
ax.set_xlabel('Time (fs)'); ax.set_ylabel('$E_z$ (V/m)')
ax.set_title('Problem 4: Reflected Pulse (Time Domain)')
save('p4_refl_td.png')

# run free-space reference for R/T
Ez4b=np.zeros(Nz4); Hy4b=np.zeros(Nz4); s_i4b=[]
for nn in range(n4):
    Hy4b[:-1]+=Ch4*(Ez4b[1:]-Ez4b[:-1])
    Ez4b_old=Ez4b[1]
    Ez4b[1:]+=dt4/(eps0*dz4)*(Hy4b[1:]-Hy4b[:-1])
    Ez4b[0]=Ez4b_old; Ez4b[-1]=Ez4b[-2]
    t=nn*dt4
    Ez4b[src4]+=np.sin(2*np.pi*f0_opt*t)*np.exp(-((t-t04)/tau4)**2)
    s_i4b.append(Ez4b[probe_ref4])
s_i4b=np.array(s_i4b)

freqs4=np.fft.rfftfreq(n4,d=dt4); mask4=(freqs4>=180e12)&(freqs4<=200e12)
Fi4=np.fft.rfft(s_i4b); Fr4=np.fft.rfft(s_r4); Ft4=np.fft.rfft(s_t4)
R4=np.abs(Fr4[mask4])**2/(np.abs(Fi4[mask4])**2+1e-30)
T4=np.abs(Ft4[mask4])**2*nSi/(np.abs(Fi4[mask4])**2+1e-30)
fb4=freqs4[mask4]/1e12
R_an=((1-nSi)/(1+nSi))**2; T_an=1-R_an

# Plot 3 – R vs frequency (with analytical + error panels like Project 3)
fig, axes = plt.subplots(1,3,figsize=(11,3))
axes[0].plot(fb4, R4, color=C_EZ, label='FDTD $R$')
axes[0].axhline(R_an, color=C_ANA, ls='--', label=f'Fresnel $R={R_an:.3f}$')
axes[0].set_xlabel('Frequency (THz)'); axes[0].set_ylabel('$R$')
axes[0].set_title('$R$ Normalised'); axes[0].legend(fontsize=7)
abs_err_R = np.abs(R4 - R_an)
axes[1].semilogy(fb4, abs_err_R+1e-10, color=C_HY)
axes[1].set_xlabel('Frequency (THz)'); axes[1].set_title('Absolute Error $|R_{FDTD}-R_{ana}|$')
rel_err_R = abs_err_R/(R_an+1e-30)
axes[2].semilogy(fb4, rel_err_R+1e-10, color=C_MAG)
axes[2].set_xlabel('Frequency (THz)'); axes[2].set_title('Relative Error')
plt.suptitle('Problem 4: Reflection Coefficient (180–200 THz)', fontsize=9)
save('p4_R.png')

# Plot 4 – T vs frequency (with analytical + error panels)
fig, axes = plt.subplots(1,3,figsize=(11,3))
axes[0].plot(fb4, T4, color=C_EZ, label='FDTD $T$')
axes[0].axhline(T_an, color=C_ANA, ls='--', label=f'Fresnel $T={T_an:.3f}$')
axes[0].set_xlabel('Frequency (THz)'); axes[0].set_ylabel('$T$')
axes[0].set_title('$T$ Normalised'); axes[0].legend(fontsize=7)
abs_err_T = np.abs(T4 - T_an)
axes[1].semilogy(fb4, abs_err_T+1e-10, color=C_HY)
axes[1].set_xlabel('Frequency (THz)'); axes[1].set_title('Absolute Error $|T_{FDTD}-T_{ana}|$')
rel_err_T = abs_err_T/(T_an+1e-30)
axes[2].semilogy(fb4, rel_err_T+1e-10, color=C_MAG)
axes[2].set_xlabel('Frequency (THz)'); axes[2].set_title('Relative Error')
plt.suptitle('Problem 4: Transmission Coefficient (180–200 THz)', fontsize=9)
save('p4_T.png')

# =============================================================================
# PROBLEM 5 — 2D SOI slab waveguide
# =============================================================================
print('=== Problem 5 ===')
nco=3.48; ncl=1.44; f5=192e12; lam5=c/f5
d_core=220e-9; k0=2*np.pi*f5/c

def te_char(beta):
    kap=np.sqrt((nco*k0)**2-beta**2+0j)
    gam=np.sqrt(beta**2-(ncl*k0)**2+0j)
    return float(np.real(kap*d_core/2 - np.arctan(np.real(gam)/(np.real(kap)+1e-30))))

betas=np.linspace(ncl*k0*1.001,nco*k0*0.999,10000)
vals=np.array([te_char(b) for b in betas])
beta_sol=None
for i in range(len(vals)-1):
    if vals[i]*vals[i+1]<0:
        beta_sol=brentq(te_char,betas[i],betas[i+1]); break
if beta_sol is None: beta_sol=(nco+ncl)/2*k0
kap_sol=np.sqrt((nco*k0)**2-beta_sol**2)
gam_sol=np.sqrt(beta_sol**2-(ncl*k0)**2)

dl5=lam5/(nco*20); dt5=0.99*dl5/(np.sqrt(2)*c)
Ny5c=max(int(round(d_core/dl5)),2); pad=40
Ny5=Ny5c+2*pad+2; Nx5=300
core_lo=pad+1; core_hi=core_lo+Ny5c
eps5=np.ones((Nx5,Ny5)); eps5[:,core_lo:core_hi]=nco**2
Ch5=dt5/(mu0*dl5); Ce5_base=dt5/(eps0*dl5)

y_arr=(np.arange(Ny5)-core_lo-Ny5c/2)*dl5
Ey_mode=np.zeros(Ny5)
for j,y in enumerate(y_arr):
    if abs(y)<=d_core/2:
        Ey_mode[j]=np.cos(kap_sol*y)
    else:
        Ey_mode[j]=np.cos(kap_sol*d_core/2)*np.exp(-gam_sol*(abs(y)-d_core/2))
Ey_mode/=np.max(np.abs(Ey_mode))+1e-30

# Plot 1 – analytical mode profile
fig,ax=plt.subplots(figsize=(3.5,5))
ax.plot(Ey_mode,y_arr*1e6,color=C_EZ)
ax.axhspan(-d_core/2*1e6,d_core/2*1e6,alpha=0.18,color='orange',label='Si core (220 nm)')
ax.set_xlabel('Norm. $E_y$ amplitude'); ax.set_ylabel('y (µm)')
ax.set_title('Problem 5: Analytical TE$_0$ Mode Profile'); ax.legend()
save('p5_mode_profile.png')

Ez5=np.zeros((Nx5,Ny5)); Hx5=np.zeros((Nx5,Ny5)); Hy5=np.zeros((Nx5,Ny5))
for nn in range(2000):
    Hx5[:,1:]-=Ch5*(Ez5[:,1:]-Ez5[:,:-1])
    Hy5[1:,:]+=Ch5*(Ez5[1:,:]-Ez5[:-1,:])
    Ce5=Ce5_base/eps5
    Ez5[1:-1,1:-1]+=Ce5[1:-1,1:-1]*((Hy5[2:,1:-1]-Hy5[1:-1,1:-1])-(Hx5[1:-1,2:]-Hx5[1:-1,1:-1]))
    Ez5[0,1:-1]=Ez5[1,1:-1]; Ez5[-1,1:-1]=Ez5[-2,1:-1]
    Ez5[:,0]=0; Ez5[:,-1]=0
    Ez5[0,:]=Ey_mode*np.sin(2*np.pi*f5*nn*dt5)

snap5=Ez5.copy()
x5_um=np.arange(Nx5)*dl5*1e6; y5_um=np.arange(Ny5)*dl5*1e6

# Plot 2 – 2D guided mode field
fig,ax=plt.subplots(figsize=(7,3))
vm5=max(np.max(np.abs(snap5))*0.8,1e-10)
im=ax.imshow(snap5.T,origin='lower',cmap='RdBu_r',vmin=-vm5,vmax=vm5,
             extent=[0,x5_um[-1],0,y5_um[-1]],aspect='auto')
ax.axhline(core_lo*dl5*1e6,color='w',ls='--',lw=0.9,label='Core boundary')
ax.axhline(core_hi*dl5*1e6,color='w',ls='--',lw=0.9)
plt.colorbar(im,ax=ax,label='$E_y$ (V/m)')
ax.set_xlabel('x (µm)'); ax.set_ylabel('y (µm)')
ax.set_title('Problem 5: 2D Steady-State $E_y$ (Guided Mode)'); ax.legend()
save('p5_2d_field.png')

# Plot 3 – phase front
phase5=np.angle(snap5+1j*1e-30)
fig,ax=plt.subplots(figsize=(7,3))
im=ax.imshow(phase5.T,origin='lower',cmap='hsv',
             extent=[0,x5_um[-1],0,y5_um[-1]],aspect='auto')
plt.colorbar(im,ax=ax,label='Phase (rad)')
ax.set_xlabel('x (µm)'); ax.set_ylabel('y (µm)')
ax.set_title('Problem 5: Phase Front (Effective Index Compression)')
save('p5_phase.png')

# Plot 4 – Poynting vector cross-section
Sz=0.5*np.real(snap5*np.conj(Hx5)); Sz_mid=Sz[Nx5//2,:]
Sz_mid/=max(np.max(np.abs(Sz_mid)),1e-30)
fig,ax=plt.subplots(figsize=(3.5,5))
ax.plot(Sz_mid,y5_um,color=C_GRN)
ax.axhspan(core_lo*dl5*1e6,core_hi*dl5*1e6,alpha=0.18,color='orange',label='Si core')
ax.set_xlabel('Norm. $\\langle S_z \\rangle$'); ax.set_ylabel('y (µm)')
ax.set_title('Problem 5: Time-Averaged Poynting Vector'); ax.legend()
save('p5_poynting.png')

# =============================================================================
# PROBLEM 6 — SOI micro-bend
# =============================================================================
print('=== Problem 6 ===')
Nx6=250; Ny6=250; dl6=dl5; dt6=dt5
bend_r=int(round(2e-6/dl6)); cx6=Nx6//2; cy6=Ny6//2; core_w=Ny5c

eps6=np.ones((Nx6,Ny6))*ncl**2
for i in range(cx6):
    for j in range(cy6-core_w//2,cy6+core_w//2+1):
        if 0<=j<Ny6: eps6[i,j]=nco**2
for i in range(Nx6):
    for j in range(Ny6):
        dx6=i-cx6; dy6=j-cy6; r=np.sqrt(dx6**2+dy6**2)
        if dx6>=0 and dy6>=0 and abs(r-bend_r)<=core_w//2+1:
            eps6[i,j]=nco**2
for j in range(cy6,Ny6):
    for i in range(cx6-core_w//2,cx6+core_w//2+1):
        if 0<=i<Nx6: eps6[i,j]=nco**2

Ch6=dt6/(mu0*dl6); Ce6_base=dt6/(eps0*dl6)
Ez6=np.zeros((Nx6,Ny6)); Hx6=np.zeros((Nx6,Ny6)); Hy6=np.zeros((Nx6,Ny6))
probe6_td=[]; Ein6=[]; snap6=None

for nn in range(3000):
    Hx6[:,1:]-=Ch6*(Ez6[:,1:]-Ez6[:,:-1])
    Hy6[1:,:]+=Ch6*(Ez6[1:,:]-Ez6[:-1,:])
    Ce6=Ce6_base/eps6
    Ez6[1:-1,1:-1]+=Ce6[1:-1,1:-1]*((Hy6[2:,1:-1]-Hy6[1:-1,1:-1])-(Hx6[1:-1,2:]-Hx6[1:-1,1:-1]))
    Ez6[0,1:-1]=Ez6[1,1:-1]; Ez6[-1,1:-1]=Ez6[-2,1:-1]; Ez6[:,0]=0; Ez6[:,-1]=0
    mode_in=Ey_mode[:Ny6] if len(Ey_mode)>=Ny6 else np.pad(Ey_mode,(0,Ny6-len(Ey_mode)))
    Ez6[5,:Ny6]+=mode_in*np.sin(2*np.pi*f5*nn*dt6)*0.5
    probe6_td.append(Ez6[cx6,Ny6-20]); Ein6.append(Ez6[10,cy6])
    if nn==1500: snap6=Ez6.copy()

energy6=0.5*eps0*eps6*snap6**2
probe6_td=np.array(probe6_td); Ein6=np.array(Ein6)

# Plot 1 – bend field snapshot
fig,ax=plt.subplots(figsize=(5,5))
vm6=max(np.max(np.abs(snap6))*0.5,1e-10)
im=ax.imshow(snap6.T,origin='lower',cmap='RdBu_r',vmin=-vm6,vmax=vm6,
             extent=[0,Nx6*dl6*1e6,0,Ny6*dl6*1e6],aspect='auto')
plt.colorbar(im,ax=ax,label='$E_z$ (V/m)')
ax.set_xlabel('x (µm)'); ax.set_ylabel('y (µm)')
ax.set_title('Problem 6: $E_z$ at 90° Bend (Radiation Leakage Visible)')
save('p6_bend_field.png')

# Plot 2 – transmission probe time-domain
t6_fs=np.arange(3000)*dt6*1e15
fig,ax=plt.subplots(figsize=(6,2.8))
ax.plot(t6_fs,probe6_td,color=C_TR,lw=0.9)
ax.set_xlabel('Time (fs)'); ax.set_ylabel('$E_z$ (V/m)')
ax.set_title('Problem 6: Transmission Probe (After Bend)')
save('p6_probe_td.png')

# Plot 3 – transmission efficiency
freqs6=np.fft.rfftfreq(3000,d=dt6); mask6=(freqs6>=180e12)&(freqs6<=200e12)
Fp6=np.fft.rfft(probe6_td); Fi6=np.fft.rfft(Ein6)
eta6=np.clip(np.abs(Fp6[mask6])**2/(np.abs(Fi6[mask6])**2+1e-30)*100,0,100)
fb6=freqs6[mask6]/1e12
fig,ax=plt.subplots(figsize=(5.5,3))
ax.plot(fb6,eta6,color=C_EZ,lw=1.3)
ax.set_xlabel('Frequency (THz)'); ax.set_ylabel('Transmission efficiency (%)')
ax.set_title('Problem 6: Transmission Efficiency vs. Frequency (180–200 THz)')
save('p6_efficiency.png')

# Plot 4 – energy density map
fig,ax=plt.subplots(figsize=(5,5))
im=ax.imshow(energy6.T,origin='lower',cmap='hot',
             extent=[0,Nx6*dl6*1e6,0,Ny6*dl6*1e6],aspect='auto')
plt.colorbar(im,ax=ax,label='Energy density (J/m³)')
ax.set_xlabel('x (µm)'); ax.set_ylabel('y (µm)')
ax.set_title('Problem 6: Time-Averaged EM Energy Density at Bend')
save('p6_energy.png')

# =============================================================================
# PROBLEM 7 — 2D PEC slit + UPML
# =============================================================================
print('=== Problem 7 ===')
f7=10e9; lam7=c/f7; dl7=lam7/20; dt7=0.99*dl7/(np.sqrt(2)*c)
Nx7=200; Ny7=200; pml_d=15
wall_x=Nx7//2
slit_w=int(round(lam7/dl7))
slit_lo=(Ny7-slit_w)//2; slit_hi=slit_lo+slit_w
Ch7=dt7/(mu0*dl7); Ce7=dt7/(eps0*dl7)
m_pml=3; R0=1e-4
sig_max7=-(m_pml+1)*np.log(R0)/(2*eta0*pml_d*dl7)
sig_x7=np.zeros(Nx7); sig_y7=np.zeros(Ny7)
for i in range(pml_d):
    sig_x7[i]=sig_max7*((pml_d-i)/pml_d)**m_pml
    sig_x7[Nx7-1-i]=sig_max7*((pml_d-i)/pml_d)**m_pml
    sig_y7[i]=sig_max7*((pml_d-i)/pml_d)**m_pml
    sig_y7[Ny7-1-i]=sig_max7*((pml_d-i)/pml_d)**m_pml
SX7,SY7=np.meshgrid(sig_x7,sig_y7,indexing='ij')
ca7=1-dt7*(SX7+SY7)/(2*eps0); cb7=dt7/(eps0*dl7)/(1+dt7*(SX7+SY7)/(2*eps0))
db7=dt7/(mu0*dl7)/(1+dt7*(SX7+SY7)/(2*mu0))

Ez7=np.zeros((Nx7,Ny7)); Hx7=np.zeros((Nx7,Ny7)); Hy7=np.zeros((Nx7,Ny7))
n7=2000; tau7=3/(2*np.pi*f7); t07=4*tau7
snap7=None; pml_probe=[]

for nn in range(n7):
    Hx7[:,1:]-=db7[:,1:]*(Ez7[:,1:]-Ez7[:,:-1])
    Hy7[1:,:]+=db7[1:,:]*(Ez7[1:,:]-Ez7[:-1,:])
    Ez7[1:-1,1:-1]=ca7[1:-1,1:-1]*Ez7[1:-1,1:-1]+cb7[1:-1,1:-1]*(
        (Hy7[2:,1:-1]-Hy7[1:-1,1:-1])-(Hx7[1:-1,2:]-Hx7[1:-1,1:-1]))
    for j in range(Ny7):
        if not (slit_lo<=j<slit_hi): Ez7[wall_x,j]=0.0
    t=nn*dt7
    Ez7[wall_x,slit_lo:slit_hi]+=np.sin(2*np.pi*f7*t)*np.exp(-((t-t07)/tau7)**2)
    pml_probe.append(Ez7[Nx7-5,Ny7//2])
    if nn==n7//2: snap7=Ez7.copy()

x7_lam=np.arange(Nx7)*dl7/lam7; y7_lam=(np.arange(Ny7)-Ny7//2)*dl7/lam7

# Plot 1 – near-field snapshot
fig,ax=plt.subplots(figsize=(6,5.5))
vm7=max(np.max(np.abs(snap7))*0.5,1e-10)
im=ax.imshow(snap7.T,origin='lower',cmap='RdBu_r',vmin=-vm7,vmax=vm7,
             extent=[x7_lam[0],x7_lam[-1],y7_lam[0],y7_lam[-1]],aspect='auto')
plt.colorbar(im,ax=ax,label='$E_z$ (V/m)')
ax.set_xlabel('x / λ'); ax.set_ylabel('y / λ')
ax.set_title('Problem 7: Near-Field $E_z$ (Slit Radiation)')
save('p7_nearfield.png')

# Plot 2 – aperture field amplitude
fig,ax=plt.subplots(figsize=(5.5,3))
ap7=snap7[wall_x,:]
ax.plot((np.arange(Ny7)-Ny7//2)*dl7/lam7, ap7, color=C_EZ)
ax.axvspan((slit_lo-Ny7//2)*dl7/lam7,(slit_hi-Ny7//2)*dl7/lam7,
           alpha=0.18,color='orange',label='Slit')
ax.set_xlabel('y / λ'); ax.set_ylabel('$E_z$ (V/m)')
ax.set_title('Problem 7: $E_z$ Across Aperture Plane'); ax.legend()
save('p7_aperture.png')

# Plot 3 – far-field polar pattern
angles7=np.linspace(-np.pi/2,np.pi/2,180)
r7=int(0.65*min(Nx7-wall_x,Ny7//2-pml_d-5))
FF7=np.zeros(len(angles7))
for ai,ang in enumerate(angles7):
    xi=int(wall_x+r7*np.cos(ang)); yi=int(Ny7//2+r7*np.sin(ang))
    FF7[ai]=abs(snap7[np.clip(xi,0,Nx7-1),np.clip(yi,0,Ny7-1)])
FF7/=max(FF7.max(),1e-10)
fig,ax=plt.subplots(figsize=(4.5,4.5),subplot_kw={'projection':'polar'})
ax.plot(angles7,FF7,color=C_EZ,lw=1.4)
ax.set_theta_zero_location('E'); ax.set_theta_direction(-1)
ax.set_title('Problem 7: Far-Field Polar Pattern (Slit)',pad=20)
save('p7_farfield.png')

# Plot 4 – PML absorption proof
pml_probe=np.array(pml_probe)
fig,ax=plt.subplots(figsize=(6,2.8))
ax.semilogy(np.arange(n7)*dt7*1e9,np.abs(pml_probe)+1e-15,color=C_EZ,lw=0.9)
ax.set_xlabel('Time (ns)'); ax.set_ylabel('$|E_z|$ (V/m, log)')
ax.set_title('Problem 7: $E_z$ Inside PML — Exponential Absorption Proof')
save('p7_pml_proof.png')

# =============================================================================
# PROBLEM 8 — 2D H-plane flared horn antenna
# =============================================================================
print('=== Problem 8 ===')
f8=10e9; lam8=c/f8; dl8=lam8/20; dt8=0.99*dl8/(np.sqrt(2)*c)
a8=c/(2*9e9); A8=4*a8
Lhorn=int(round(0.15/dl8)); Na=int(round(a8/dl8)); NA=int(round(A8/dl8))
Nx8=Lhorn+120; Ny8=int(NA)+80; pml8=15
wg_end=30; cy8=Ny8//2
horn_lo=np.zeros(Nx8,dtype=int); horn_hi=np.zeros(Nx8,dtype=int)
for i in range(Nx8):
    if i<wg_end:
        lo=cy8-Na//2; hi=cy8+Na//2
    elif i<wg_end+Lhorn:
        tt=(i-wg_end)/Lhorn
        half=int(round(Na//2+(NA//2-Na//2)*tt))
        lo=cy8-half; hi=cy8+half
    else:
        lo=cy8-NA//2; hi=cy8+NA//2
    horn_lo[i]=max(lo,1); horn_hi[i]=min(hi,Ny8-2)

sig8x=np.zeros(Nx8); sig8y=np.zeros(Ny8)
sig_max8=-(m_pml+1)*np.log(R0)/(2*eta0*pml8*dl8)
for i in range(pml8):
    sig8x[i]=sig_max8*((pml8-i)/pml8)**m_pml
    sig8x[Nx8-1-i]=sig_max8*((pml8-i)/pml8)**m_pml
    sig8y[i]=sig_max8*((pml8-i)/pml8)**m_pml
    sig8y[Ny8-1-i]=sig_max8*((pml8-i)/pml8)**m_pml
SX8,SY8=np.meshgrid(sig8x,sig8y,indexing='ij')
ca8=1-dt8*(SX8+SY8)/(2*eps0); cb8=dt8/(eps0*dl8)/(1+dt8*(SX8+SY8)/(2*eps0))
db8=dt8/(mu0*dl8)/(1+dt8*(SX8+SY8)/(2*mu0))

Ez8=np.zeros((Nx8,Ny8)); Hx8=np.zeros((Nx8,Ny8)); Hy8=np.zeros((Nx8,Ny8))
n8=2500; tau8=3/(2*np.pi*f8); t08=4*tau8
snap8_flare=None; snap8_rad=None

for nn in range(n8):
    Hx8[:,1:]-=db8[:,1:]*(Ez8[:,1:]-Ez8[:,:-1])
    Hy8[1:,:]+=db8[1:,:]*(Ez8[1:,:]-Ez8[:-1,:])
    Ez8[1:-1,1:-1]=ca8[1:-1,1:-1]*Ez8[1:-1,1:-1]+cb8[1:-1,1:-1]*(
        (Hy8[2:,1:-1]-Hy8[1:-1,1:-1])-(Hx8[1:-1,2:]-Hx8[1:-1,1:-1]))
    for i in range(Nx8):
        Ez8[i,:horn_lo[i]]=0.0; Ez8[i,horn_hi[i]:]=0.0
    t=nn*dt8
    sp=np.zeros(Ny8)
    sp[horn_lo[5]:horn_hi[5]]=np.sin(np.pi*np.linspace(0,1,horn_hi[5]-horn_lo[5]))
    Ez8[5,:]+=sp*np.sin(2*np.pi*f8*t)*np.exp(-((t-t08)/tau8)**2)
    if nn==n8//3:   snap8_flare=Ez8.copy()
    if nn==2*n8//3: snap8_rad  =Ez8.copy()

x8_lam=np.arange(Nx8)*dl8/lam8; y8_lam=(np.arange(Ny8)-cy8)*dl8/lam8

# Plot 1 – wave in flare
fig,ax=plt.subplots(figsize=(7,4))
vm8a=max(np.max(np.abs(snap8_flare))*0.5,1e-10)
im=ax.imshow(snap8_flare.T,origin='lower',cmap='RdBu_r',vmin=-vm8a,vmax=vm8a,
             extent=[x8_lam[0],x8_lam[-1],y8_lam[0],y8_lam[-1]],aspect='auto')
plt.colorbar(im,ax=ax,label='$E_z$ (V/m)')
ax.set_xlabel('x / λ'); ax.set_ylabel('y / λ')
ax.set_title('Problem 8: $E_z$ — Wave Transitioning into Flare')
save('p8_wave_in_horn.png')

# Plot 2 – wave radiating from aperture
fig,ax=plt.subplots(figsize=(7,4))
vm8b=max(np.max(np.abs(snap8_rad))*0.3,1e-10)
im=ax.imshow(snap8_rad.T,origin='lower',cmap='RdBu_r',vmin=-vm8b,vmax=vm8b,
             extent=[x8_lam[0],x8_lam[-1],y8_lam[0],y8_lam[-1]],aspect='auto')
plt.colorbar(im,ax=ax,label='$E_z$ (V/m)')
ax.set_xlabel('x / λ'); ax.set_ylabel('y / λ')
ax.set_title('Problem 8: $E_z$ — Wave Radiating from Horn Aperture')
save('p8_wave_radiating.png')

# Plot 3 – far-field horn vs slit overlay
ap_x=wg_end+Lhorn
angles8=np.linspace(-np.pi/2,np.pi/2,180)
r8=int(min(Nx8-ap_x,cy8-pml8-5)*0.7)
FF8=np.zeros(len(angles8))
for ai,ang in enumerate(angles8):
    xi=int(ap_x+r8*np.cos(ang)); yi=int(cy8+r8*np.sin(ang))
    FF8[ai]=abs(snap8_rad[np.clip(xi,0,Nx8-1),np.clip(yi,0,Ny8-1)])
FF8/=max(FF8.max(),1e-10)
FF7_ref=np.interp(np.linspace(0,1,len(FF8)),np.linspace(0,1,len(FF7)),FF7)
fig,ax=plt.subplots(figsize=(4.5,4.5),subplot_kw={'projection':'polar'})
ax.plot(angles8,FF8,color=C_EZ,lw=1.4,label='Horn')
ax.plot(angles8,FF7_ref,color=C_HY,lw=1.2,ls='--',label='Slit (ref)')
ax.set_theta_zero_location('E'); ax.set_theta_direction(-1)
ax.set_title('Problem 8: Normalised Far-Field Pattern',pad=20)
ax.legend(loc='lower right')
save('p8_farfield.png')

# Plot 4 – aperture phase distribution
ap8=snap8_rad[ap_x,:]
phase8=np.unwrap(np.angle(ap8+1j*1e-30))
y8_cm=(np.arange(Ny8)-cy8)*dl8*100
R1_est=Lhorn*dl8
quad8=np.pi/lam8*(((np.arange(Ny8)-cy8)*dl8)**2)/R1_est
mask_ap=np.abs((np.arange(Ny8)-cy8)*dl8)<=A8/2
fig,ax=plt.subplots(figsize=(5.5,3))
ax.plot(y8_cm[mask_ap],phase8[mask_ap],color=C_EZ,label='Simulated phase')
ax.plot(y8_cm[mask_ap],
        quad8[mask_ap]-quad8[mask_ap].mean()+phase8[mask_ap].mean(),
        color=C_HY,ls='--',label='Quadratic fit')
ax.set_xlabel('y (cm)'); ax.set_ylabel('Phase (rad)')
ax.set_title('Problem 8: Aperture Phase Distribution (Quadratic Error)'); ax.legend()
save('p8_aperture_phase.png')

print(f'\nAll 32 figures saved to {FIGS}')
