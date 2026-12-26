import pygame as py


class Box:
    def __init__(self, x: float, y: float, size: float):
        self.x, self.y = x, y
        self.size = size
        self.rect = py.Rect((0,0),(size,size))
        self.rect.center = x,y

    def update(self, dx: float, dt):
        speed = 400
        if dx > 0:
            self.x += speed*dt
            self.rect.centerx = self.x
        elif dx < 0:
            self.x -= speed*dt
            self.rect.centerx = self.x 

    def draw(self, screen: py.Surface):
        py.draw.rect(screen,(0,200,0),self.rect)