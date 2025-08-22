# 필요한 모듈들 불러옴
from numpy import deg2rad, rad2deg, sin, cos, arcsin, arccos, sqrt
import numpy as np
import pandas as pd
from math import sin, cos, asin, acos, sqrt, floor
import scipy
import scipy.constants
from matplotlib import pyplot as plt
from sympy import symbols, Eq, solve, nsolve
from pprint import pprint

# 필요한 상수들 정의해둠
NM = 10 ** (-9)
m = scipy.constants.value('electron mass')      # 9.1093837015e-31 kg
e = scipy.constants.value('elementary charge')  # 1.602176634e-19 C
h = scipy.constants.value('Planck constant')    # 6.62607015e-34 J Hz^-1

def solveForD(volt, pi_deg, n=1):
    '''
    주어진 volt에서 pi_deg도 만큼 회절이 일어나기 위해 필요한 면간 거리를 계산함
    volt : 가속 전압
    pi_deg : 입사한 전자선과 회절된 전자선 사이 이루는 각 (회절각, 60분법)
    n : 회절의 차수. 기본값 1. (order of diffraction)
    '''
    theta_deg = 90 - (float)(pi_deg / 2)
    theta_rad = deg2rad(theta_deg)
    d = n * h / (2*sin(theta_rad)* sqrt(2*m*e*volt))
    return d

def solveForV(d, pi_deg, n=1):
    '''
    주어진 면간거리 d에서 pi_deg만큼 회절이 일어나기 위해 필요한 전압을 계산함
    d : 면간거리
    pi_deg : 입사한 전자선과 회절된 전자선 사이 이루는 각
    n : 회절의 차수. 기본값 1. (order of diffraction)
    '''
    theta_deg = 90 - (float)(pi_deg / 2)
    theta_rad = deg2rad(theta_deg)
    v = n**2 * h**2 / (8 * m * e * d**2 * sin(theta_rad)**2)
    return v

def graph_v_by_theta_with_d_given(elem_name_eng, d):
    '''
    면간거리 d가 주어지면 회절각의 보각의 절반인 theta와 가속전압 v에 대해 theta-v 그래프를 그림
    '''
    theta_degs = [i for i in range(1, 46)]
    volts = [solveForV(d, n=1, theta_deg = i, pi_deg = None) for i in theta_degs]


    plt.plot(theta_degs, volts)
    plt.title(f"Required Voltages by Incident Degree (theta) of {elem_name_eng} ({d*(10**9):.3f}nm)")
    plt.xlabel('Incident Degree (°)')
    plt.ylabel('Voltage (V)')
    # plt.yticks(np.arange(40, 90, 5))
    plt.ylim([0, 10000])
    plt.grid(True)
    plt.show()

def graph_v_by_d_with_pi_given(pi_deg1, pi_deg2, pi_deg3):
    '''
    pi_deg1, pi_deg2, pi_deg3 만큼의 회절 각도로 회절이 일어나기 위한 v를
    x축을 면간거리 d, 세로축을 필요한 가속전압 v로 하여 d에 대해 각각 그래프로 나타냄.
    이때, pi_deg1에 대해 회절의 차수 n=1, n=2, n=3인 그래프 세개가 그려지며 나머지 pi_deg에 대해도 각각 세개씩 그림
    '''
    ds = calculate_interplanar_distances(confs['Nickel'])
    distances = np.arange(0.01, 0.5, 0.01)   # 0.01nm ~ 0.5nm 까지 범위
    volts_1 = [solveForV(d*NM, pi_deg=pi_deg1) for d in distances]
    volts_2 = [solveForV(d*NM, pi_deg=pi_deg2) for d in distances]
    volts_3 = [solveForV(d*NM, pi_deg=pi_deg3) for d in distances]
    volts_4 = [solveForV(d*NM, pi_deg=pi_deg1, n = 2) for d in distances]
    volts_5 = [solveForV(d*NM, pi_deg=pi_deg2, n = 2) for d in distances]
    volts_6 = [solveForV(d*NM, pi_deg=pi_deg3, n = 2) for d in distances]
    volts_7 = [solveForV(d*NM, pi_deg=pi_deg1, n = 3) for d in distances]
    volts_8 = [solveForV(d*NM, pi_deg=pi_deg2, n = 3) for d in distances]
    volts_9 = [solveForV(d*NM, pi_deg=pi_deg3, n = 3) for d in distances]
    plt.plot(distances, volts_1, label='30n1°', color='r')
    plt.plot(distances, volts_2, label='45n1°', color='b')
    plt.plot(distances, volts_3, label='60n1°', color='g')
    plt.plot(distances, volts_4, label='30n2°', color='r', linestyle='dashed')
    plt.plot(distances, volts_5, label='45n2°', color='b', linestyle='dashed')
    plt.plot(distances, volts_6, label='60n2°', color='g', linestyle='dashed')
    plt.plot(distances, volts_7, label='30n3°', color='r', linestyle='dotted')
    plt.plot(distances, volts_8, label='45n3°', color='b', linestyle='dotted')
    plt.plot(distances, volts_9, label='60n3°', color='g', linestyle='dotted')
    # for index, _d in ds.items():
    #     plt.vlines(_d / NM, 0, 100, color='gray', linestyle='dotted', linewidth=1, alpha=0.6)
    #     plt.text(_d/ NM, -2, index, rotation=90, fontsize=4)
    plt.title(f"Required Voltages by Distances for Diffraction Degree (pi)°")
    plt.xlabel('Distance (nm)')
    plt.ylabel('Required Voltage (V)')
    plt.ylim([0, 75])
    plt.yticks(np.arange(0, 70, 5))
    plt.legend(loc="upper right")
    plt.grid(True)
    plt.show()

# 결정의 구조들을 모아둠
confs = {
    # 출처 : https://www.webelements.com/silicon/crystal_structure.html
    'Nickel' : {'structure': 'ccp', 'a':0.3524*NM, 'b': 0.3524*NM, 'c' : 0.3524*NM, 'alpha' : 90, 'beta' :90, 'gamma':90},
    'Zinc' : {'structure': 'hcp','a':0.26649*NM, 'b': 0.26659*NM, 'c' : 0.49468*NM, 'alpha' : 90, 'beta':90, 'gamma':120},
    'Silicon' : {'structure': 'diamond', 'a':0.54309*NM, 'b': 0.54309*NM, 'c' : 0.54309*NM, 'alpha' : 90, 'beta':90, 'gamma':90}
}

# 결정 면간 간격 계산하는 함수
def calculate_interplanar_distances(conf:dict, max_miller:int):
    # 설정된 결정 conf 딕셔너리를 넣어주면 설정된 최대 밀러지수 안에서 가능한 모든
    # 결정면 간격을 {(밀러지수) : (결정면 간격)}의 딕셔너리로 리턴함
    # conf : 결정의 구성
    # max_miller : 밀러지수의 h, k, l값이 가질 수 있는 최댓값
    name = list(conf.keys())[0]
    a, b, c = symbols('a b c')
    alpha, beta, gamma = symbols('alpha beta gamma')
    d = symbols('d')
    h, k, l = symbols('h k l')
    hexagonal_expr = Eq(d**2, 1 / (4/3 * (h**2 + h*k + k**2)/ a**2  + l**2 / c**2))
    cubic_expr = Eq(d**2, 1/((h**2 + k**2 + l**2)/a**2))
    ds = dict()
    ress = list()
    hkls = list()
    for _h in range(max_miller+1):
        for _k in range(max_miller):
            for _l in range(max_miller):
                if _h == 0 and _k == 0 and _l == 0:
                    continue
                hkls.append((_h, _k, _l))

    # 서로의 정수배가 되는 벡터가 있으면 가장 간단한 정수비의 것만을 남기기 위해
    # 에라토스테네스의 체처럼 지워감
    for _h, _k, _l in hkls:
        i = 2
        while True:
            try :
                hkls.remove((_h * i, _k * i, _l * i))
                i = i+1
            except ValueError:
                break

    for _h, _k, _l in hkls:
        if conf['structure'] == 'ccp' or conf['structure'] == 'diamond':
            expr = cubic_expr.subs([(a, conf['a']), (b, conf['b']), (c, conf['c']), (alpha, conf['alpha']), (beta, conf['beta']), (gamma, conf['gamma']),
                            (h, _h), (k, _k), (l, _l)])

        elif conf['structure'] == 'hcp':
            expr = hexagonal_expr.subs([(a, conf['a']), (b, conf['b']), (c, conf['c']), (alpha, conf['alpha']), (beta, conf['beta']), (gamma, conf['gamma']),
                                (h, _h), (k, _k), (l, _l)])
        res = solve(expr, d, check=False)
        # 값 중복 확인하기 위한 리스트와 비교함
        if res[1] not in ress :
            ress.append(res[1])
            ds.update({f'{_h}{_k}{_l}' : res[1]})
    return ds

dict_nickel_ds = calculate_interplanar_distances(confs['Nickel'], 3)
pprint(dict_nickel_ds)

dict_zinc_ds = calculate_interplanar_distances(confs['Zinc'], 3)
pprint(dict_zinc_ds)

dict_silicon_ds = calculate_interplanar_distances(confs['Silicon'], 3)
pprint(dict_silicon_ds)

# tan값 계산하는 함수
def calculate_tan_by_d_and_v(dict_ds:dict, v:int=3600, n:int=1):
    '''
    가속전압 v가 주어졌을때 함수에 입력된 d들에 대해 회절각에 대한 tan 값들을 딕셔너리로 반환
    dict_ds : {(밀러지수) : (면간 거리)} 형태의 딕셔너리
    v : 가속전압. 기본값 3600. (단위 volt)
    -> dict_tans : {(밀러지수) : (tan값)}의 형태의 딕셔너리
    '''
    dict_tans = dict()
    for elem in list(dict_ds.items()):
        miller = elem[0]
        d = elem[1]
        lam = h / (sqrt(2*m*e*v))
        tan = (n*lam*sqrt(4*d**2-n**2*lam**2))/(n**2*lam**2 - 2*d**2)
        dict_tans.update({f'{miller}' : tan})
    return dict_tans

dict_nickel_tans_n1 = calculate_tan_by_d_and_v(dict_nickel_ds, n=1)
pprint(dict_nickel_tans_n1)

dict_nickel_tans_n2 = calculate_tan_by_d_and_v(dict_nickel_ds, n=2)
pprint(dict_nickel_tans_n2)

dict_nickel_tans_n3 = calculate_tan_by_d_and_v(dict_nickel_ds, n=3)
pprint(dict_nickel_tans_n3)

dict_nickel_tans_n4 = calculate_tan_by_d_and_v(dict_nickel_ds, n=4)
pprint(dict_nickel_tans_n4)

dict_zinc_tans_n1 = calculate_tan_by_d_and_v(dict_zinc_ds, n=1)
pprint(dict_zinc_tans_n1)

dict_silicon_tans_n1 = calculate_tan_by_d_and_v(dict_silicon_ds)
pprint(dict_silicon_tans_n1)

# 3차원 그래프 그려주는 모듈
from mpl_toolkits.mplot3d import Axes3D
from matplotlib.pyplot import cm

# m, e, h등 상수는 위에서 이미 정의됨
# m=float(9109*10^-34)
# e=float(16021773349*10^-29)
# h=float(662607015*10^-42)

# 필요한 수들 정의
volt = 3600
lam= h / sqrt(2*m*e*volt)
detector_dist = 1.5

# 그래프 초기화
fig = plt.figure()
ax = fig.add_subplot(projection = '3d')

# 색깔 지정할 수 있게 해주는 이터레이터
color_iter = iter(cm.hsv(np.arange(0, 1+1/len(dict_nickel_ds), 1/len(dict_nickel_ds))))

for miller, d in list(dict_nickel_ds.items()):
    # 2dsin(theta) = n * lam에서 n에 따라 sin(theta)가 달라지는데
    # 그래프 표현을 가장 예쁘게 하기 위해 sin(theta)가 1에 최대한 가깝도록 n의 값을 정함
    n = floor(2*d / lam)
    print(f"{miller} ({d / NM:.3f}nm) : lam/2d = {(lam / (2*d))} -> sin(theta) = {n * lam/(2*d)} (n={n})")
    theta = asin(n* lam/(2* d))
    cone_radius = detector_dist * cos(theta)

    # 검출기에 닿는 전자들이 z축 위 한 점을 중심으로 만드는 원 위 3차원 좌표 720개를 구함
    ones = np.ones(720)
    w = np.arange(0, 360, 0.5)
    x = cone_radius * np.cos(w)
    y = cone_radius * np.sin(w)
    z = ones * detector_dist * np.sin(theta)

    # 원을 하나 그림
    color = next(color_iter)
    ax.scatter(x, y, z, s=10, alpha=0.07, color=color)

ax.set_title("Expected Diffraction Detection of Polycrystalline Nickel")
ax.set_xlabel('x (cm)')
ax.set_ylabel('y (cm)')
ax.set_zlabel('z (cm)')
plt.savefig('graph')

ax.view_init(elev=30, azim=215)
plt.show()

# 그래프 초기화
fig = plt.figure()
ax = fig.add_subplot(projection = '3d')

# 색깔 지정할 수 있게 해주는 이터레이터
color_iter = iter(cm.hsv(np.arange(0, 1+1/len(dict_nickel_ds), 1/len(dict_nickel_ds))))

miller, d  = list(dict_nickel_ds.items())[0]
# 2dsin(theta) = n * lam에서 n에 따라 sin(theta)가 달라지는데
# 그래프 표현을 가장 예쁘게 하기 위해 sin(theta)가 1에 최대한 가깝도록 n의 값을 정함
n = floor(2*d / lam)
print(f"{miller} ({d / NM:.3f}nm) : lam/2d = {(lam / (2*d))} -> sin(theta) = {n * lam/(2*d)} (n={n})")
theta = asin(n* lam/(2* d))
cone_radius = detector_dist * cos(theta)

# 검출기에 닿는 전자들이 z축 위 한 점을 중심으로 만드는 원 위 3차원 좌표 720개를 구함
ones = np.ones(720)
w = np.arange(0, 360, 0.5)
x = cone_radius * np.cos(w)
y = cone_radius * np.sin(w)
z = ones * detector_dist * np.sin(theta)

# 원을 하나 그림
color = next(color_iter)
ax.scatter(x, y, z, s=10, alpha=0.07, color=color)

ax.set_title("Expected Diffraction Detection of Monocrystalline Nickel(001)")
ax.set_xlabel('x (cm)')
ax.set_ylabel('y (cm)')
ax.set_zlabel('z (cm)')
plt.savefig('graph')

ax.view_init(elev=30, azim=215)
plt.show()

# 그래프 초기화
fig = plt.figure()
ax = fig.add_subplot(projection = '3d')

# 색깔 지정할 수 있게 해주는 이터레이터
color_iter = iter(cm.hsv(np.arange(0, 1+1/len(dict_zinc_ds), 1/len(dict_zinc_ds))))

for miller, d in list(dict_zinc_ds.items()):
    # 2dsin(theta) = n * lam에서 n에 따라 sin(theta)가 달라지는데
    # 그래프 표현을 가장 예쁘게 하기 위해 sin(theta)가 1에 최대한 가깝도록 n의 값을 정함
    n = floor(2*d / lam)
    print(f"{miller} ({d / NM:.3f}nm) : lam/2d = {(lam / (2*d))} -> sin(theta) = {n * lam/(2*d)} (n={n})")
    theta = asin(n* lam/(2* d))
    cone_radius = detector_dist * cos(theta)

    # 검출기에 닿는 전자들이 z축 위 한 점을 중심으로 만드는 원 위 3차원 좌표 720개를 구함
    ones = np.ones(720)
    w = np.arange(0, 360, 0.5)
    x = cone_radius * np.cos(w)
    y = cone_radius * np.sin(w)
    z = ones * detector_dist * np.sin(theta)

    # 원을 하나 그림
    color = next(color_iter)
    ax.scatter(x, y, z, s=10, alpha=0.07, color=color)

ax.set_title("Expected Diffraction Detection of Polycrystalline Zinc")
ax.set_xlabel('x (cm)')
ax.set_ylabel('y (cm)')
ax.set_zlabel('z (cm)')
plt.savefig('graph')

ax.view_init(elev=30, azim=215)
plt.show()

# 그래프 초기화
fig = plt.figure()
ax = fig.add_subplot(projection = '3d')

# 색깔 지정할 수 있게 해주는 이터레이터
color_iter = iter(cm.hsv(np.arange(0, 1+1/len(dict_zinc_ds), 1/len(dict_zinc_ds))))

miller, d  = list(dict_zinc_ds.items())[0]
# 2dsin(theta) = n * lam에서 n에 따라 sin(theta)가 달라지는데
# 그래프 표현을 가장 예쁘게 하기 위해 sin(theta)가 1에 최대한 가깝도록 n의 값을 정함
n = floor(2*d / lam)
print(f"{miller} ({d / NM:.3f}nm) : lam/2d = {(lam / (2*d))} -> sin(theta) = {n * lam/(2*d)} (n={n})")
theta = asin(n* lam/(2* d))
cone_radius = detector_dist * cos(theta)

# 검출기에 닿는 전자들이 z축 위 한 점을 중심으로 만드는 원 위 3차원 좌표 720개를 구함
ones = np.ones(720)
w = np.arange(0, 360, 0.5)
x = cone_radius * np.cos(w)
y = cone_radius * np.sin(w)
z = ones * detector_dist * np.sin(theta)

# 원을 하나 그림
color = next(color_iter)
ax.scatter(x, y, z, s=10, alpha=0.07, color=color)

ax.set_title("Expected Diffraction Detection of Monocrystalline Zinc(001)")
ax.set_xlabel('x (cm)')
ax.set_ylabel('y (cm)')
ax.set_zlabel('z (cm)')
plt.savefig('graph')

ax.view_init(elev=30, azim=215)
plt.show()

# 그래프 초기화
fig = plt.figure()
ax = fig.add_subplot(projection = '3d')

# 색깔 지정할 수 있게 해주는 이터레이터
color_iter = iter(cm.hsv(np.arange(0, 1+1/len(dict_silicon_ds), 1/len(dict_silicon_ds))))

for miller, d in list(dict_silicon_ds.items()):
    # 2dsin(theta) = n * lam에서 n에 따라 sin(theta)가 달라지는데
    # 그래프 표현을 가장 예쁘게 하기 위해 sin(theta)가 1에 최대한 가깝도록 n의 값을 정함
    n = floor(2*d / lam)
    print(f"{miller} ({d / NM:.3f}nm) : lam/2d = {(lam / (2*d))} -> sin(theta) = {n * lam/(2*d)} (n={n})")
    theta = asin(n* lam/(2* d))
    cone_radius = detector_dist * cos(theta)

    # 검출기에 닿는 전자들이 z축 위 한 점을 중심으로 만드는 원 위 3차원 좌표 720개를 구함
    ones = np.ones(720)
    w = np.arange(0, 360, 0.5)
    x = cone_radius * np.cos(w)
    y = cone_radius * np.sin(w)
    z = ones * detector_dist * np.sin(theta)

    # 원을 하나 그림
    color = next(color_iter)
    ax.scatter(x, y, z, s=10, alpha=0.07, color=color)

ax.set_title("Expected Diffraction Detection of Polycrystalline Silicion")
ax.set_xlabel('x (cm)')
ax.set_ylabel('y (cm)')
ax.set_zlabel('z (cm)')
plt.savefig('graph')

ax.view_init(elev=30, azim=215)
plt.show()

# 그래프 초기화
fig = plt.figure()
ax = fig.add_subplot(projection = '3d')

# 색깔 지정할 수 있게 해주는 이터레이터
color_iter = iter(cm.hsv(np.arange(0, 1+1/len(dict_silicon_ds), 1/len(dict_silicon_ds))))

miller, d  = list(dict_silicon_ds.items())[0]
# 2dsin(theta) = n * lam에서 n에 따라 sin(theta)가 달라지는데
# 그래프 표현을 가장 예쁘게 하기 위해 sin(theta)가 1에 최대한 가깝도록 n의 값을 정함
n = floor(2*d / lam)
print(f"{miller} ({d / NM:.3f}nm) : lam/2d = {(lam / (2*d))} -> sin(theta) = {n * lam/(2*d)} (n={n})")
theta = asin(n* lam/(2* d))
cone_radius = detector_dist * cos(theta)

# 검출기에 닿는 전자들이 z축 위 한 점을 중심으로 만드는 원 위 3차원 좌표 720개를 구함
ones = np.ones(720)
w = np.arange(0, 360, 0.5)
x = cone_radius * np.cos(w)
y = cone_radius * np.sin(w)
z = ones * detector_dist * np.sin(theta)

# 원을 하나 그림
color = next(color_iter)
ax.scatter(x, y, z, s=10, alpha=0.07, color=color)

ax.set_title("Expected Diffraction Detection of Monocrystalline Silicon(001)")
ax.set_xlabel('x (cm)')
ax.set_ylabel('y (cm)')
ax.set_zlabel('z (cm)')
plt.savefig('graph')

ax.view_init(elev=30, azim=215)
plt.show()