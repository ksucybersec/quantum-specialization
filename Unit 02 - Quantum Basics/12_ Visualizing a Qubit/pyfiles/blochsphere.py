#Matplotlib-only stand-in for qutip's Bloch sphere.
#module 12 uses this automatically when the qutip package is not installed.
#It implements just the parts of qutip.Bloch that the notebook uses
#(view, xlabel/ylabel/zlabel, add_vectors, add_points, show), drawn the same
#way qutip draws them, so the notebook behaves identically with or without
#qutip.

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch
from mpl_toolkits.mplot3d import proj3d


class Arrow3D(FancyArrowPatch):
    #A 3-D arrow patch (same technique qutip uses internally)
    def __init__(self, xs, ys, zs, *args, **kwargs):
        FancyArrowPatch.__init__(self, (0, 0), (0, 0), *args, **kwargs)
        self._verts3d = xs, ys, zs

    def _project(self):
        xs3d, ys3d, zs3d = self._verts3d
        xs, ys, zs = proj3d.proj_transform(xs3d, ys3d, zs3d, self.axes.M)
        self.set_positions((xs[0], ys[0]), (xs[1], ys[1]))
        return np.min(zs)

    #matplotlib >= 3.5 calls do_3d_projection(); older versions call draw()
    def do_3d_projection(self, renderer=None):
        return self._project()

    def draw(self, renderer):
        self._project()
        FancyArrowPatch.draw(self, renderer)


class Bloch:
    def __init__(self, fig=None):
        self.fig = fig
        self.view = [-60, 30]                  #[azimuth, elevation] in degrees
        self.figsize = [5, 5]
        self.xlabel = ['$x$', '']
        self.ylabel = ['$y$', '']
        self.zlabel = ['$\\left|0\\right>$', '$\\left|1\\right>$']
        self.xlpos = [1.2, -1.2]
        self.ylpos = [1.2, -1.2]
        self.zlpos = [1.2, -1.2]
        self.font_color = 'black'
        self.font_size = 20
        self.sphere_color = '#FFDDDD'
        self.sphere_alpha = 0.2
        self.frame_color = 'gray'
        self.frame_alpha = 0.2
        self.vector_color = ['g', '#CC6600', 'b', 'r']
        self.vector_width = 3
        self.vectors = []
        self.point_color = ['b', 'r', 'g', '#CC6600']
        self.point_marker = ['o', 's', 'd', '^']
        self.point_size = [55, 62, 65, 75]
        self.points = []

    def add_vectors(self, vectors):
        vectors = np.asarray(vectors, dtype=float)
        if vectors.ndim == 1:
            self.vectors.append(vectors)
        else:
            for vec in vectors:
                self.vectors.append(vec)

    def add_points(self, points, meth='s'):
        #Same call signature as qutip: `points` is one point [x, y, z] or an
        #array of shape (3, N) -- rows are the x, y and z coordinates.
        points = np.asarray(points, dtype=float)
        if points.ndim == 1:
            points = points[:, np.newaxis]
        self.points.append(points)

    def clear(self):
        self.vectors = []
        self.points = []

    def render(self):
        if self.fig is None:
            self.fig = plt.figure(figsize=self.figsize)
        try:
            self.axes = self.fig.add_subplot(projection='3d',
                                             azim=self.view[0],
                                             elev=self.view[1])
        except TypeError:   #older matplotlib: pass the view separately
            self.axes = self.fig.add_subplot(projection='3d')
            self.axes.view_init(azim=self.view[0], elev=self.view[1])
        try:
            self.axes.set_box_aspect((1, 1, 1))   #keep the sphere round
        except AttributeError:
            pass
        self.axes.grid(False)
        self.axes.set_axis_off()
        self.axes.set_xlim3d(-0.7, 0.7)
        self.axes.set_ylim3d(-0.7, 0.7)
        self.axes.set_zlim3d(-0.7, 0.7)

        #transparent sphere surface and wireframe
        u = np.linspace(0, 2 * np.pi, 25)
        v = np.linspace(0, np.pi, 25)
        x = np.outer(np.cos(u), np.sin(v))
        y = np.outer(np.sin(u), np.sin(v))
        z = np.outer(np.ones(np.size(u)), np.cos(v))
        self.axes.plot_surface(x, y, z, rstride=2, cstride=2, linewidth=0,
                               color=self.sphere_color, alpha=self.sphere_alpha)
        self.axes.plot_wireframe(x, y, z, rstride=5, cstride=5,
                                 color=self.frame_color, alpha=self.frame_alpha)

        #equator and a vertical great circle
        circ = np.linspace(0, 2 * np.pi, 100)
        self.axes.plot(np.cos(circ), np.sin(circ), zs=0, zdir='z',
                       lw=1, color=self.frame_color, alpha=self.frame_alpha)
        self.axes.plot(np.cos(circ), np.sin(circ), zs=0, zdir='x',
                       lw=1, color=self.frame_color, alpha=self.frame_alpha)

        #axis lines through the center
        span = np.linspace(-1.0, 1.0, 2)
        self.axes.plot(span, 0 * span, zs=0, zdir='z',
                       lw=1, color=self.frame_color, alpha=self.frame_alpha)
        self.axes.plot(0 * span, span, zs=0, zdir='z',
                       lw=1, color=self.frame_color, alpha=self.frame_alpha)
        self.axes.plot(0 * span, span, zs=0, zdir='y',
                       lw=1, color=self.frame_color, alpha=self.frame_alpha)

        #axis labels (same plotting-axis convention as qutip:
        #data (x,y,z) is drawn at plot coordinates (y,-x,z))
        opts = {'fontsize': self.font_size, 'color': self.font_color,
                'horizontalalignment': 'center', 'verticalalignment': 'center'}
        self.axes.text(0, -self.xlpos[0], 0, self.xlabel[0], **opts)
        self.axes.text(0, -self.xlpos[1], 0, self.xlabel[1], **opts)
        self.axes.text(self.ylpos[0], 0, 0, self.ylabel[0], **opts)
        self.axes.text(self.ylpos[1], 0, 0, self.ylabel[1], **opts)
        self.axes.text(0, 0, self.zlpos[0], self.zlabel[0], **opts)
        self.axes.text(0, 0, self.zlpos[1], self.zlabel[1], **opts)

        #point sets as scatter markers on the sphere (same plotting-axis
        #convention as the vectors below: data (x,y,z) drawn at (y,-x,z))
        for k, pts in enumerate(self.points):
            self.axes.scatter(np.real(pts[1]), -np.real(pts[0]),
                              np.real(pts[2]),
                              s=self.point_size[k % len(self.point_size)],
                              marker=self.point_marker[k % len(self.point_marker)],
                              color=self.point_color[k % len(self.point_color)],
                              alpha=1, edgecolor=None, zdir='z')

        #state vectors as arrows from the origin
        for k, vec in enumerate(self.vectors):
            color = self.vector_color[k % len(self.vector_color)]
            xs3d = vec[1] * np.array([0, 1])
            ys3d = -vec[0] * np.array([0, 1])
            zs3d = vec[2] * np.array([0, 1])
            arr = Arrow3D(xs3d, ys3d, zs3d, mutation_scale=20,
                          lw=self.vector_width, arrowstyle='-|>', color=color)
            self.axes.add_artist(arr)

    def show(self):
        self.render()
        plt.show()
        plt.close(self.fig)   #close it so the inline backend doesn't display it a second time
        self.fig = None       #a fresh figure will be created on the next render
