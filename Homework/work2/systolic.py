from sympy import *
array_len = 7
hs = Array([Symbol(f'h{i}') for i in range(7)])
now_x = Array([0 for i in range(7)])
now_y = Array([0 for i in range(7)])

pipe_reg = 0

def elementwise_product(a, b):
    return Array([x * y for x, y in zip(a, b)])


for i in range(24):
    if i % 2 == 0:
        if i:
            print(f'Tick {i}, rising edge, previous lw got {bus_data}')
        bus_data = Symbol(f'x{i//2}')
        print(f'Tick {i}, before falling edge, sw write {bus_data} to bus')
    else:
        print(f'Tick {i}, before falling edge, lw')
        bus_data = 0

    pipe_reg = now_y[0]
    print(f'Tick {i}, falling edge, pipe reg got {pipe_reg}')
    print(f'Tick {i}, falling edge, on bus got {bus_data}')
    now_x = Array([bus_data, *now_x[:-1]])
    print(f'Tick {i}, falling edge, now_x shifted, {now_x}')
    now_y = Array([*now_y[1:], 0])
    print(f'Tick {i}, falling edge, now_y shifted, {now_y}')
    

    # Combination Circuit
    now_product = elementwise_product(now_x, hs)
    now_y = now_y + now_product
    bus_data = pipe_reg

    print(f'Tick {i}, before next rising edge, combination circuit result {now_y}')
    print(f'Tick {i}, before next rising edge, write {pipe_reg} to bus')
