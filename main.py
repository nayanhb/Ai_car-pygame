import sys
from obstacle import Obstacle
from sensor import Sensor
from box import Box
from population import Pop
from neural_natwork import AI

import pygame as py
import random

TEST = True
INIT_BEST = False

if TEST:
    py.init()
    
    font = py.font.Font(None,100)
    clock = py.time.Clock()
    screen = py.display.set_mode((0, 0), py.FULLSCREEN)
    WIDTH, HEIGHT = screen.get_size()
    
    agent = {
        "car": Box(WIDTH // 2, HEIGHT - 200, 100),
        "crashed": False
    }
    agent["sens"] = Sensor(agent["car"])
    agent["ai"] = AI(agent["car"], agent["sens"])
    
    agent["ai"].load()
    
    walls = []
    spawn_timer, spawn_intervel = 1, 2
    
    borders = ((10, 0), (10, HEIGHT)), ((WIDTH - 10, 0), (WIDTH - 10, HEIGHT))
    
    dist = 0
    dogh = 0
    ray = True
    running = True
    while running:
        """
        *
        * Logic
        *
        """
        dt = clock.tick() / 1000
        for event in py.event.get():
            if event.type == py.QUIT:
                running = False
            if event.type == py.MOUSEBUTTONDOWN:
                ray = False if ray else True
            if event.type == py.KEYDOWN:
                if event.key == py.K_e:
                    running = False
                
        spawn_timer += dt
        if spawn_timer > spawn_intervel:
            walls.append(Obstacle(random.uniform(0, WIDTH - 300), 200, 300, WIDTH,550))
            spawn_timer = 0
        
        c = len(walls)
        walls = [wall for wall in walls if wall.y < HEIGHT - 200]
        c_ = len(walls)
        if c > c_:
            dogh += 1
        for wall in walls:
            wall.update(dt)
        
        if agent["crashed"]:
            agent = {
                "car": Box(WIDTH // 2, HEIGHT - 200, 100),
                "crashed": False
            }
            agent["sens"] = Sensor(agent["car"])
            agent["ai"] = AI(agent["car"], agent["sens"])
            
            agent["ai"].load()
            
            walls = []
            dogh = 0
            
        car: Box = agent["car"]
        sens: Sensor = agent["sens"]
        ai: AI = agent["ai"]
            
        sens.update(borders,walls)
        move = ai.feedforward()
        if car.size//2 < car.x < WIDTH - car.size//2:
            if move == 1:
                car.update(-1,dt)
            elif move == 2:
                car.update(1, dt)
            car.x = WIDTH - car.size // 2 - 2 if car.x >= WIDTH - car.size//2 else car.x
            car.x = car.size // 2 + 2 if car.size//2 >= car.x else car.x
            car.rect.centerx = car.x  # ty: ignore[invalid-assignment]
                
        for wall in walls:
            if wall.rectl.colliderect(car.rect) or wall.rectr.colliderect(car.rect):
                agent['crashed'] = True
        
        
        dist += 10 * dt
        """
        *
        * Draw
        *
        """
        screen.fill((15, 20, 18))
        
        for wall in walls:
            wall.draw(screen)
        
        agent["car"].draw(screen) if  not agent["crashed"] else None
        if ray and not agent["crashed"]:
            agent["sens"].draw(screen)
        
        dogh_t = font.render(str(dogh),0,(255,255,255))
        screen.blit(dogh_t,(10,10))
        
        py.display.flip()
        
    py.quit()
    
    sys.exit()
        
    
py.init()

font = py.font.Font(None,100)
clock = py.time.Clock()
screen = py.display.set_mode((0, 0), py.FULLSCREEN)
WIDTH, HEIGHT = screen.get_size()

agents = Pop(100,WIDTH,HEIGHT, INIT_BEST)

walls = []
spawn_timer, spawn_intervel = 1, 2

borders = ((10, 0), (10, HEIGHT)), ((WIDTH - 10, 0), (WIDTH - 10, HEIGHT))

dist = 0
gen = 0
ray = True
running = True
while running:
    """
    *
    * Logic
    *
    """
    dt = clock.tick() / 1000
    for event in py.event.get():
        if event.type == py.QUIT:
            running = False
        if event.type == py.MOUSEBUTTONDOWN:
            ray = False if ray else True
        if event.type == py.KEYDOWN:
            if event.key == py.K_s:
                agents.best().save() if agents.best() != None else None
            
    spawn_timer += dt
    if spawn_timer > spawn_intervel:
        walls.append(Obstacle(random.uniform(0, WIDTH - 300), 200, 300, WIDTH,400))
        spawn_timer = 0
    
    
    walls = [wall for wall in walls if wall.y < HEIGHT - 200]
    for wall in walls:
        wall.update(dt)
    
    for agent in agents.pop:
        if agent["crashed"]:
            continue
        
        car: Box = agent["car"]
        sens: Sensor = agent["sens"]
        ai: AI = agent["ai"]
        
        sens.update(borders,walls)
        move = ai.feedforward()
        if car.size//2 < car.x < WIDTH - car.size//2:
            if move == 1:
                car.update(-1,dt)
            elif move == 2:
                car.update(1, dt)
            car.x = WIDTH - car.size // 2 - 2 if car.x >= WIDTH - car.size//2 else car.x
            car.x = car.size // 2 + 2 if car.size//2 >= car.x else car.x
            car.rect.centerx = car.x  # ty: ignore[invalid-assignment]
            
        for wall in walls:
            if wall.rectl.colliderect(car.rect) or wall.rectr.colliderect(car.rect):
                agent['crashed'] = True
    
    agents.cal_fitness(dist)
    
    dist += 10 * dt
    """
    *
    * Draw
    *
    """
    screen.fill((15, 20, 18))
    
    gen_t = font.render(str(gen),0,(255,255,255))

    screen.blit(gen_t,(10,10))
    for wall in walls:
        wall.draw(screen)
    for agent in agents.pop:
        agent["car"].draw(screen) if  not agent["crashed"] else None
        if ray and not agent["crashed"]:
            agent["sens"].draw(screen)
        
    gen_t = font.render(str(gen),0,(255,255,255))
    screen.blit(gen_t,(10,10))
    
    py.display.flip()
    
    """
    *
    * next gen
    *
    """
    if all(agent["crashed"] for agent in agents.pop):
        agents.reproduce()
        walls = []
        gen += 1
        dist = 0

py.quit()