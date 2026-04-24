# ---------------------------------------------------------------------------- #
### Packages
import numpy
import scipy
from matplotlib import pyplot
# ---------------------------------------------------------------------------- #

class CoulombCrystal():
    """
    CoulombCrystal: Class to work with Coulomb crystals

    Instances of this class represent Coulomb crystals, made of a number, `N`,
    of charged particles with the same mass `M` and same charge `q`.

    The charged particles are confined in the harmonic potential

        V(Rx, Ry, Rz) = M/2 * (wx**2 * Rx**2 + wy**2 * Ry**2 + wz**2 * Rz**2) .

    Attributes
    ----------
    N : int
        Number of particles in the crystal.
    M : float
        Particle mass in units of kilogram (kg).
    q : float
        Particle charge in units of Coulomb (C).
    w : float
        Frequency scale in units of 2pi*Hz.
        Used to obtain:
            - Length scale: l0 = (q**2 / (4*pi*eps0*M*w**2))**(1/3)
            - Energy scale: M/2 * w**2 * l0**2
    l0 : float
        Length scale in units of metre (m).
    wx : float
        Trap frequency in x-direction in units of `w`. If `None`, the
        dimension is 'frozen out', i.e., wx -> inf.
    wy : float
        Trap frequency in y-direction in units of `w`. If `None`, the
        dimension is 'frozen out', i.e., wy -> inf.
    wz : float
        Trap frequency in z-direction in units of `w`. If `None`, the
        dimension is 'frozen out', i.e., wz -> inf.
    dim : int
        Spatial dimension of the Coulomb crystal, e.g., two if one frequency
        is `None`.
    R0 : None, ndarray
        Particle equilibrium positions in units of `l0`.
    """

    ### Parameters
    __epsilon = 1e-12 # Assumed machine epsilon
    __eps0 = 8.8541878188e-12 # Vacuum permittivity

    def __init__(self: "CoulombCrystal",
                 N: int,
                 M: float,
                 q: float,
                 w: float,
                 wx: (float, None),
                 wy: (float, None),
                 wz: (float, None)) -> None:
        """
        Initialise a Coulomb crystal.

        Parameters
        ----------
        self : CoulombCrystal
            Instance of class `CoulombCrystal`.
        N : int
            Number of particles in the crystal.
        M : float
            Particle mass in units of kilogram (kg).
        q : float
            Particle charge in units of Coulomb (C).
        w : float
            Frequency scale in units of 2pi*Hz.
            Used to obtain:
                - Length scale: l0 = (q**2 / (4*pi*eps0*M*w**2))**(1/3)
                - Energy scale: M/2 * w**2 * l0**2
        wx : float
            Trap frequency in x-direction in units of `w`. If `None`, the
            dimension is 'frozen out', i.e., wx -> inf.
        wy : float
            Trap frequency in y-direction in units of `w`. If `None`, the
            dimension is 'frozen out', i.e., wy -> inf.
        wz : float
            Trap frequency in z-direction in units of `w`. If `None`, the
            dimension is 'frozen out', i.e., wz -> inf.
        """
        self.N = N
        self.M = M
        self.q = q
        self.w = w
        self.l0 = (q**2/(4*numpy.pi*self.__eps0*M*(2*numpy.pi*w)**2))**(1/3)
        self.wx = wx
        self.wy = wy
        self.wz = wz
        self.dim = 3
        if wx is None: self.dim -= 1
        if wy is None: self.dim -= 1
        if wz is None: self.dim -= 1
        if not self.dim:
            raise ValueError("CoulombCrystal: Not all frequencies can be None.")
        self.__nonzero_ws = list()
        for freq in [wx, wy, wz]:
            if freq is not None:
                self.__nonzero_ws.append(freq)
            else:
                continue
        self.R0 = None

    def __str__(self: "CoulombCrystal") -> str:
        """
        String method.

        Parameters
        ----------
        self : CoulombCrystal
            Instance of class `CoulombCrystal`.

        Returns
        ----------
        str
            String representation of argument.
        """
        string = ( "\n"
                   "--------------------------------------------------\n"
                   "Coulomb crystal\n"
                   "\n"
                   "Number of constituents (N): {:d}\n"
                   "Mass of each constituent (M): {:1.5E} kg\n"
                   "Charge of each constituent (q): {:1.5E} C\n"
                   "Frequency unit (w): 2pi x {:1.5E} Hz\n"
                   "Length unit (l0): {:1.5E} m\n"
                   "Trapping frequencies:\n" )
        for wi, ws in zip([self.wx, self.wy, self.wz], ["wx", "wy", "wz"]):
            if wi is None:
                string += "    {:s}: 'frozen out'\n".format(ws)
            else:
                string += "    {:s} = 2pi x {:1.5E} Hz\n".format(ws, wi*self.w)
        string = string.format(self.N, self.M, self.q, self.w, self.l0)
        string += "--------------------------------------------------\n"
        return string

    def copy(self: "CoulombCrystal") -> "CoulombCrystal":
        """
        Copy an instance of `CoulombCrystal`.

        Parameters
        ----------
        self : CoulombCrystal
            Instance of `CoulombCrystal` to copy.

        Returns
        ----------
        CoulombCrystal
            Copy of argument.
        """
        cpy = CoulombCrystal(self.N,
                             self.M,
                             self.q,
                             self.w,
                             self.wx,
                             self.wy,
                             self.wz)
        if self.R0 is not None:
            cpy.R0 = self.R0.copy()
        return cpy

    def V(self: "CoulombCrystal",
          R: numpy.ndarray) -> float:
        """
        Potential energy function.

        Parameters
        ----------
        self : CoulombCrystal
            Instance of class `CoulombCrystal`.
        R : ndarray
            Position [R1, R2, ...], where `Ri` (i=1, ..., N) is the
            `self.dim`-dimensional position vector of the i-th particle
            in units of `l0`.

        Returns
        ----------
        float
            Potential energy in units of M/2 * w**2 * l0**2.
        """

        # Convert if necessary
        if isinstance(R, list): R = numpy.array(R)

        # Single-body terms
        result = 0
        for k in range(self.N):
            for l, freq in enumerate(self.__nonzero_ws):
                result += (freq*R[self.dim*k+l])**2

        # Coulomb interaction
        for k in range(self.N):
            Rk = R[self.dim*k:self.dim*(k+1)]
            for l in range(k):
                Rl = R[self.dim*l:self.dim*(l+1)]
                dist = numpy.sqrt(numpy.sum((Rk-Rl)**2))
                result += 2/dist

        return result

    def HessV(self: "CoulombCrystal",
              R: numpy.ndarray) -> list:
        """
        Hessian of potential energy function.

        Parameters
        ----------
        self : CoulombCrystal
            Instance of class `CoulombCrystal`.
        R : ndarray
            Position [R1, R2, ...], where `Ri` (i=1, ..., N) is the
            `self.dim`-dimensional position vector of the i-th particle
            in units of `l0`.

        Returns
        ----------
        list
            Returned is the list [H, D, O].
                - H: Hessian matrix in units of M * w**2.
                - D, O: Matrices obeying D = O.T @ H @ O. O is a rotation and
                        D is a diagonal matrix, which contains the squared
                        frequencies of the crystal's eigenmodes in units of w.
        """

        # Convert if necessary
        if isinstance(R, list): R = numpy.array(R)

        # Trap contribution
        H = numpy.zeros((self.dim, self.dim))
        for i, wi in enumerate(self.__nonzero_ws): H[i][i] = wi**2
        H = numpy.kron(numpy.eye(self.N), H)

        # Coulomb-interaction contribution
        for k in range(self.N):
            Rk = R[self.dim*k:self.dim*(k+1)]
            for l in range(k):
                Rl = R[self.dim*l:self.dim*(l+1)]

                # Elementary (structure) matrix
                S = numpy.zeros((self.N, self.N))
                S[k][l] = 1; S[l][k] = 1; S[k][k] = -1; S[l][l] = -1

                # Structure contributions
                dist2 = numpy.sum((Rk-Rl)**2)
                A = numpy.eye(self.dim)-3*numpy.outer(Rk-Rl, Rk-Rl)/dist2
                A /= numpy.sqrt(dist2)**3

                H += numpy.kron(S, A)

        # Diagonalise Hessian and prepare result
        D, O = numpy.linalg.eigh(H)
        result = [H, numpy.diag(D), O]

        return result

    def equilibrium_positions(self: "CoulombCrystal",
                              bounds: (None, numpy.ndarray) = None) -> None:
        """
        Compute particle equilibrium positions.

        This method sets the value of `self.R0`.

        Parameters
        ----------
        self : CoulombCrystal
            Instance of class `CoulombCrystal`.
        bounds : None, ndarray
            List [(a1, b1), ..., (aNdim, bNdim)]. The bounds (bi > ai;
            i=1, ..., N*dim) set the range for the annealing, for each of
            the N*dim possible directions. Here, `ai` and `bi` are in units
            of `l0`. The default values are `ai = -N/2` and `bi = N/2`,
            for all i=1, ..., N.
        """

        # Apply default for bounds, if not supplied
        if bounds is None: bounds = [(-self.N/2, self.N/2)]*self.N*self.dim

        # Dual annealing: find good estimate of global minimum within set bounds
        result = scipy.optimize.dual_annealing(self.V,
                                               bounds,
                                               no_local_search=True)

        # Improve found minimum
        result = scipy.optimize.minimize(self.V,
                                         result["x"],
                                         method="L-BFGS-B",
                                         options={"ftol": self.__epsilon,
                                                  "gtol": self.__epsilon,
                                                  "maxiter": 10000})

        # Save result in instance
        self.R0 = result["x"]

    def _injection3d(self: "CoulombCrystal",
                      v: numpy.ndarray) -> numpy.ndarray:
        """
        Apply injection map to vector to make it three-dimensional.

        Parameters
        ----------
        self : CoulombCrystal
            Instance of class `CoulombCrystal`.
        v : ndarray
            Vector to apply injection map to.

        Returns
        ----------
        ndarray
            Three-dimensional version of input vector `v`.
        """
        v3d = numpy.zeros((3*self.N,))
        if self.dim == 3: v3d = v
        if self.dim == 2:
            if self.wx:
                for k in range(self.N): v3d[3*k] = v[2*k]
            if self.wy:
                if self.wx:
                    for k in range(self.N): v3d[3*k+1] = v[2*k+1]
                else:
                    for k in range(self.N): v3d[3*k+1] = v[2*k]
            if self.wz:
                for k in range(self.N): v3d[3*k+2] = v[2*k+1]
        if self.dim == 1:
            if not self.wx and not self.wy:
                for k in range(self.N):
                    v3d[3*k+2] = v[k]
            if not self.wy and not self.wz:
                for k in range(self.N):
                    v3d[3*k] = v[k]
            if not self.wz and not self.wx:
                for k in range(self.N):
                    v3d[3*k+1] = v[k]
        return v3d

    def show_crystal(self: "CoulombCrystal",
                     size: (float, None) = None) -> None:
        """
        Visualise Coulomb crystal in a three-dimensional plot.

        Parameters
        ----------
        self : CoulombCrystal
            Instance of class `CoulombCrystal`.
        size : float
            Axis bounds are (-size, size) for all three axes, in units of `l0`.
            Default is `size = N/2`.
        """

        # Apply default for bounds, if not supplied
        if size is None: size = self.N/2

        # Check for equilibrium positions
        if self.R0 is None:
            raise ValueError("CoulombCrystal: No equilibrium positions found.")

        # Fill R0 with zeros at correct spots
        R0 = self._injection3d(self.R0.copy())

        # Transform to metres
        R0 *= self.l0
        size *= self.l0

        # Plot equilibrium positions
        fig = pyplot.figure(figsize=(8, 8))
        ax = fig.add_subplot(1, 1, 1, projection="3d")
        for k in range(self.N):
            pyplot.plot(R0[3*k], R0[3*k+1], R0[3*k+2],
                        "ko",
                        ls="",
                        markersize=10)
        ax.set_xlim(-size, size)
        ax.set_ylim(-size, size)
        ax.set_zlim(-size, size)
        ax.set_xlabel("X [m]")
        ax.set_ylabel("Y [m]")
        ax.set_zlabel("Z [m]")
        ax.set_aspect("equal")
        pyplot.show()

    def show_mode(self: "CoulombCrystal",
                  which: int,
                  O: numpy.ndarray,
                  size: (float, None) = None,
                  scale: float = .1) -> None:
        """
        Visualise the structure of a collective crystal mode.

        Parameters
        ----------
        self : CoulombCrystal
            Instance of class `CoulombCrystal`.
        which : int
            Selects mode, which=1, ..., N*dim, to be visualised.
        O : ndarray
            A rotation which diagonalises the Hessian at equilibrium. To obtain
            it, run the following code:

                c.equilibrium_positions()
                _, _, O = c.HessV(c.R0)

        size : float
            Axis bounds are (-size, size) for all three axes, in units of `l0`.
            Default is `size = N/2`.
        scale : float
            Increase/reduce size of mode-structure indicators for visibility.
        """

        # Apply default for size, if not supplied
        if size is None: size = self.N/2

        # Check input
        if not which in range(1, self.dim*self.N+1):
            raise ValueError("CoulombCrystal: Only which=1, ..., N*dim valid.")

        # Get vector associated to requested mode
        q = O[:,which-1]

        # Inject R0 and q into three-dimensional space
        R03d = self._injection3d(self.R0.copy())
        q3d = self._injection3d(q)

        # Extract single ion displacements in metres
        dRs = [q3d[3*k:3*(k+1)] for k in range(self.N)]
        dRs = [scale*self.l0*self.N*dR for dR in dRs]

        # Transform remaining quantities to micrometres
        R03d *= self.l0; size *= self.l0

        # Plot equilibrium positions with indicators for selected mode
        fig = pyplot.figure(figsize=(8, 8))
        ax = fig.add_subplot(1, 1, 1, projection="3d")
        for k in range(self.N):
            pyplot.plot(R03d[3*k], R03d[3*k+1], R03d[3*k+2],
                        "ko", ls="", markersize=10)
            pyplot.plot([R03d[3*k], R03d[3*k]+dRs[k][0]],
                        [R03d[3*k+1], R03d[3*k+1]+dRs[k][1]],
                        [R03d[3*k+2], R03d[3*k+2]+dRs[k][2]],
                        "r-", lw=2)
        ax.set_xlim(-size, size)
        ax.set_ylim(-size, size)
        ax.set_zlim(-size, size)
        ax.set_xlabel("X [m]")
        ax.set_ylabel("Y [m]")
        ax.set_zlabel("Z [m]")
        ax.set_aspect("equal")
        pyplot.show()

class IonCrystal(CoulombCrystal):
    """
    IonCrystal: Class to work with cold trapped-ion Coulomb crystals.

    Instances of this class represent trapped-ion Coulomb crystals, made of a
    number, `N`, of ions with the same mass `M` and charge `q`.

    The ions are confined in the harmonic potential

        V(Rx, Ry, Rz) = M/2 * (wx**2 * Rx**2 + wy**2 * Ry**2 + wz**2 * Rz**2) .

    Attributes
    ----------
    N : int
        Number of ions in the crystal.
    M : float
        Ion mass in units of Dalton (u).
    q : float
        Ion charge in units of the elementary charge (e > 0).
    w : float
        Frequency scale in units of 2pi*MHz.
        Used to obtain:
            - Length scale: l0 = (q**2 / (4*pi*eps0*M*w**2))**(1/3)
            - Energy scale: M/2 * w**2 * l0**2
    l0 : float
        Length scale in units of micrometre (um).
    wx : float
        Trap frequency in x-direction in units of `w`. If `None`, the
        dimension is 'frozen out', i.e., wx -> inf.
    wy : float
        Trap frequency in y-direction in units of `w`. If `None`, the
        dimension is 'frozen out', i.e., wy -> inf.
    wz : float
        Trap frequency in z-direction in units of `w`. If `None`, the
        dimension is 'frozen out', i.e., wz -> inf.
    dim : int
        Spatial dimension of the trapped-ion Coulomb crystal, e.g., two if
        one frequency is `None`.
    R0 : None, ndarray
        Ion equilibrium positions in units of `l0`.
    """

    ### Parameters
    __u = 1.66053906892e-27 # Dalton (u)
    __e = 1.602176634e-19 # Elementary charge (e)

    def __init__(self: "IonCrystal",
                 N: int,
                 M: float,
                 q: int,
                 w: float,
                 wx: (float, None),
                 wy: (float, None),
                 wz: (float, None)) -> None:
        """
        Initialise a cold trapped-ion Coulomb crystal.

        Parameters
        ----------
        self : IonCrystal
            Instance of class `IonCrystal`.
        N : int
            Number of ions in the crystal.
        M : float
            Ion mass in units of Dalton (u).
        q : int
            Ion charge in units of the elementary charge (e > 0).
        w : float
            Frequency scale in units of 2pi*MHz.
            Used to obtain:
                - Length scale: l0 = (q**2 / (4*pi*eps0*M*w**2))**(1/3)
                - Energy scale: M/2 * w**2 * l0**2
        wx : float
            Trap frequency in x-direction in units of `w`. If `None`, the
            dimension is 'frozen out', i.e., wx -> inf.
        wy : float
            Trap frequency in y-direction in units of `w`. If `None`, the
            dimension is 'frozen out', i.e., wy -> inf.
        wz : float
            Trap frequency in z-direction in units of `w`. If `None`, the
            dimension is 'frozen out', i.e., wz -> inf.
        """
        coulomb_crystal = CoulombCrystal.__init__(self,
                                                  N,
                                                  M*self.__u,
                                                  q*self.__e,
                                                  w*1e6,
                                                  wx,
                                                  wy,
                                                  wz)
        self.l0 = self.l0*1e6
        self.M = M
        self.q = q
        self.w = w

    def __str__(self: "IonCrystal") -> str:
        """
        String method.

        Parameters
        ----------
        self : IonCrystal
            Instance of class `IonCrystal`.

        Returns
        ----------
        str
            String representation of argument.
        """
        string = ( "\n"
                   "--------------------------------------------------\n"
                   "Ion crystal\n"
                   "\n"
                   "Number of ions (N): {:d}\n"
                   "Mass (M): {:1.5E} u\n"
                   "Charge (q): {:d} e\n"
                   "Frequency unit (w): 2pi x {:1.5E} MHz\n"
                   "Length unit (l0): {:1.5E} um\n"
                   "Trapping frequencies:\n" )
        for wi, ws in zip([self.wx, self.wy, self.wz], ["wx", "wy", "wz"]):
            if wi is None:
                string += "    {:s}: 'frozen out'\n".format(ws)
            else:
                string += "    {:s} = 2pi x {:1.5E} MHz\n".format(ws, wi*self.w)
        string = string.format(self.N, self.M, self.q, self.w, self.l0)
        string += "--------------------------------------------------\n"
        return string

    def equilibrium_positions(self: "IonCrystal",
                              bounds: (None, numpy.ndarray) = None,
                              order: (None, str) = None) -> None:
        """
        Compute ion equilibrium positions.

        This method sets the value of `self.R0`.

        Parameters
        ----------
        self : IonCrystal
            Instance of class `IonCrystal`.
        bounds : None, ndarray
            List [(a1, b1), ..., (aNdim, bNdim)]. The bounds (bi > ai;
            i=1, ..., N*dim) set the range for the annealing, for each of
            the N*dim possible directions. Here, `ai` and `bi` are in units
            of `l0`. The default values are `ai = -N/2` and `bi = N/2`,
            for all i=1, ..., N.
        order : None, string
            Ordering of ion equilibrium positions in the vector `self.R0`,
            i.e.,

                [ R1x, R1y, R1z,
                  R2x, R2y, R2z,
                  .
                  .
                  .
                  RNx, RNy, RNz ] .

            Possible values for `order` are:
                None    : Random ordering.
                'axial' : Ordering according to R1z <= R2z <= ... <= RNz.
        """

        # Compute equilibrium positions
        CoulombCrystal.equilibrium_positions(self, bounds)

        # Sort equilibrium positions
        if order is None:
            return None
        elif order == "axial":
            if self.wz is None:
                raise ValueError("CoulombCrystal: No axial sort for wz=None.")
            self.R0 = self.R0.reshape((self.N, self.dim), order="C", copy=False)
            Rzs = (self.R0.T[-1]).copy()
            indices = numpy.argsort(Rzs)
            self.R0 = self.R0[indices]
            self.R0 = self.R0.reshape((self.N*self.dim,), order="C", copy=False)
        else:
            raise ValueError("CoulombCrystal: Order is either None or 'axial'.")

    def show_crystal(self: "IonCrystal",
                     size: (float, None) = None) -> None:
        """
        Visualise cold trapped-ion Coulomb crystal in a three-dimensional plot.

        Parameters
        ----------
        self : IonCrystal
            Instance of class `IonCrystal`.
        size : float
            Axis bounds are (-size, size) for all three axes, in units of `l0`.
            Default is `size = N/2`.
        """

        # Apply default for bounds, if not supplied
        if size is None: size = self.N/2

        # Check for equilibrium positions
        if self.R0 is None:
            raise ValueError("IonCrystal: No equilibrium positions found.")

        # Fill R0 with zeros at correct spots
        R0 = self._injection3d(self.R0.copy())

        # Transform to metres
        R0 *= self.l0
        size *= self.l0

        # Plot equilibrium positions
        fig = pyplot.figure(figsize=(8, 8))
        ax = fig.add_subplot(1, 1, 1, projection="3d")
        for k in range(self.N):
            pyplot.plot(R0[3*k], R0[3*k+1], R0[3*k+2],
                        "ko",
                        ls="",
                        markersize=10)
        ax.set_xlim(-size, size)
        ax.set_ylim(-size, size)
        ax.set_zlim(-size, size)
        ax.set_xlabel("X [um]")
        ax.set_ylabel("Y [um]")
        ax.set_zlabel("Z [um]")
        ax.set_aspect("equal")
        pyplot.show()

    def show_mode(self: "IonCrystal",
                  which: int,
                  O: numpy.ndarray,
                  size: (float, None) = None,
                  scale: float = .1) -> None:
        """
        Visualise the structure of a collective ion-crystal mode.

        Parameters
        ----------
        self : IonCrystal
            Instance of class `IonCrystal`.
        which : int
            Selects mode, which=1, ..., N*dim, to be visualised.
        O : ndarray
            A rotation which diagonalises the Hessian at equilibrium. To obtain
            it, run the following code:

                c.equilibrium_positions()
                _, _, O = c.HessV(c.R0)

        size : float
            Axis bounds are (-size, size) for all three axes, in units of `l0`.
            Default is `size = N/2`.
        scale : float
            Increase/reduce size of mode-structure indicators for visibility.
        """

        # Apply default for size, if not supplied
        if size is None: size = self.N/2

        # Check input
        if not which in range(1, self.dim*self.N+1):
            raise ValueError("IonCrystal: Only which=1, ..., N*dim valid.")

        # Get vector associated to requested mode
        q = O[:,which-1]

        # Inject R0 and q into three-dimensional space
        R03d = self._injection3d(self.R0.copy())
        q3d = self._injection3d(q)

        # Extract single ion displacements in metres
        dRs = [q3d[3*k:3*(k+1)] for k in range(self.N)]
        dRs = [scale*self.l0*self.N*dR for dR in dRs]

        # Transform remaining quantities to micrometres
        R03d *= self.l0; size *= self.l0

        # Plot equilibrium positions with indicators for selected mode
        fig = pyplot.figure(figsize=(8, 8))
        ax = fig.add_subplot(1, 1, 1, projection="3d")
        for k in range(self.N):
            pyplot.plot(R03d[3*k], R03d[3*k+1], R03d[3*k+2],
                        "ko", ls="", markersize=10)
            pyplot.plot([R03d[3*k], R03d[3*k]+dRs[k][0]],
                        [R03d[3*k+1], R03d[3*k+1]+dRs[k][1]],
                        [R03d[3*k+2], R03d[3*k+2]+dRs[k][2]],
                        "r-", lw=2)
        ax.set_xlim(-size, size)
        ax.set_ylim(-size, size)
        ax.set_zlim(-size, size)
        ax.set_xlabel("X [um]")
        ax.set_ylabel("Y [um]")
        ax.set_zlabel("Z [um]")
        ax.set_aspect("equal")
        pyplot.show()



### Example
if __name__ == "__main__":

    ### Settings
    N = 3 # Number of ions
    M = 88 # Mass of Strontium isotope without isospin
    q = 1 # Charge of a singly-ionised Strontium atom
    w = 1 # Frequency scale in units of 2pi*MHz
    wx = 1.45 # Radial trapping frequency in units of w
    wy = None # 'Freeze out' y-direction
    wz = 1 # Axial trapping frequency in units of w

    ### Initialise ion crystal
    c = IonCrystal(N, M, q, w, wx, wy, wz)

    ### Print cold trapped ion Coulomb crystal
    print(c)

    ### Compute equilibrium positions and plot cold trapped ion Coulomb crystal
    c.equilibrium_positions(order="axial")
    c.show_crystal()

    ### Compute collective modes and visualise them
    _, _, O = c.HessV(c.R0)
    for which in range(1, c.N*c.dim+1):
        c.show_mode(which, O)
