import os
import numpy as np
#import matplotlib.pyplot as plt
import trimesh
import pymeshlab as meshlab
import base64
import yaml
import h5py
import matplotlib.pyplot as plt
from PIL import Image

def write_arr(X, fil, type='float32'):
    data = (type, list(X.shape), )
    fil.write(f'[ "{type}", {list(X.shape)}, "')
    fil.write(base64.b64encode(X.astype(type)).decode('utf-8'))
    fil.write('" ]')

def conv_tuple_arr(data_tuple):
    X = np.frombuffer(base64.decodebytes(bytearray(data_tuple[2].encode('utf-8'))), dtype=data_tuple[0])
    X = X.reshape(data_tuple[1])
    return X

class MeshTool():
    def __init__(self, file):
        self.failed = False
        self.inertiaIsDiagonal = False
        if file[-3:]==".h5":
            self.load_h5(file)
        else:
            self.load(file)
            self.file = file

    def load(self, file):
        print('=== loading mesh: ', file)
        self.filebase = os.path.splitext(file)[0]
        self.tmesh = trimesh.load(file, force='mesh')
        try:
            scene_or_mesh = trimesh.load(file, force='mesh')
        except Exception as e:
            print(e)
            print('  load failed:', file)
            return None

        if isinstance(scene_or_mesh, trimesh.Scene):
            if len(scene_or_mesh.geometry) == 0:
                self.tmesh = None
                self.failed = True
            else:
                # we lose texture information here
                self.tmesh = trimesh.util.concatenate(
                    tuple(trimesh.Trimesh(vertices=g.vertices, faces=g.faces)
                        for g in scene_or_mesh.geometry.values()))
        else:
            assert(isinstance(scene_or_mesh, trimesh.Trimesh))
            self.tmesh = scene_or_mesh

    def view(self):
        self.tmesh.show(resolution=(300,300))

    def report(self):
        print('  #V:', self.tmesh.vertices.shape,
              '  #T:', self.tmesh.faces.shape, end='')
        if hasattr(self.tmesh.visual, 'vertex_colors'):
            print('  #C:', self.tmesh.visual.vertex_colors.shape, end='')
        if hasattr(self.tmesh.visual, 'uv') and  hasattr(self.tmesh.visual.uv, 'shape'):
            print('  #uv:', self.tmesh.visual.uv.shape, end='')
        print(f'  [{self.filebase}]')

    def autoScale(self):
        scale = 1
        #if self.mesh.scale > 10000:
        #    scale = 1e-5
        #elif self.mesh.scale > 1000:
        #    scale = 1e-4
        if self.tmesh.scale > 200:
            scale = 1e-3
        elif self.tmesh.scale > 20:
            scale = 1e-2
        elif self.tmesh.scale > 2:
            scale = 1e-1
        #translate = -mesh.centroid
        translate = -.5*(self.tmesh.bounds[0]+self.tmesh.bounds[1])
        matrix = np.eye(4)
        matrix[0:3, 3] = translate
        matrix[0:3, 0:4] *= scale
        self.tmesh.apply_transform(matrix)

    def transformInertia(self, verbose=False):
        print("prior COM" , self.tmesh.center_mass)
        print("prior inertia\n" , self.tmesh.moment_inertia)

        U, D, V = np.linalg.svd(self.tmesh.moment_inertia)

        # Ensure proper rotation  
        if np.linalg.det(V) < 0:
            V[:, -1] *= -1

        matrix = np.eye(4)
        matrix[0:3, 3] = V @ (-self.tmesh.center_mass)  # Move center of mass to origin
        matrix[0:3, 0:3] = V  # Rotate the mesh to align with principal axes

        self.tmesh.apply_transform(matrix)

        if verbose:
            print("COM after transformation:" , self.tmesh.center_mass)
            print("Inertia after transfromation:\n" , self.tmesh.moment_inertia)
        self.inertiaIsDiagonal = True

        return np.linalg.inv(matrix)

    def repair_trimesh(self, mergeTolerance=1e-6):
        print('   - trimesh repair')
        try:
            trimesh.constants.tol.merge = mergeTolerance
            self.tmesh.process(validate=True)
            trimesh.repair.fill_holes(self.tmesh)
            trimesh.repair.fix_inversion(self.tmesh, multibody=True)
        except Exception as e:
            print('  --- repair failed ---', e)
            print('  --- this might be a trimesh bug: change order within mesh.process method')
            self.failed = True
            exit(0) # this might be a trimesh bug: change order within mesh.process method

        # if self.mesh.visual != None:
            # self.mesh.visual.uv = np.array([[0,0]])

    def repair_meshlab(self, merge_threshold=1e-4, make_convex=False, decimate=False):
        print('   - meshlab repair')
        mlmesh = meshlab.Mesh(vertex_matrix=self.tmesh.vertices, face_matrix=self.tmesh.faces)
        ms = meshlab.MeshSet()
        ms.add_mesh(mlmesh)

        if make_convex:
            ms.apply_filter('generate_convex_hull')

        if merge_threshold>0.:
            if decimate:
                ms.apply_filter('meshing_decimation_clustering', threshold=meshlab.PureValue(merge_threshold))
            else:
                ms.apply_filter('meshing_merge_close_vertices', threshold=meshlab.PureValue(merge_threshold))

        if not make_convex:
            ms.apply_filter('meshing_repair_non_manifold_edges')
            ms.apply_filter('meshing_close_holes', maxholesize=1000)
        
        # ms.apply_filter('meshing_remove_t_vertices')
        # ms.apply_filter('meshing_repair_non_manifold_edges')
        # ms.apply_filter('meshing_close_holes', maxholesize=1000)
        # ms.apply_filter('meshing_decimation_quadric_edge_collapse', targetfacenum=0, targetperc=0.5)
        # ms.print_filter_list()
        # print(ms.filter_parameter_values('meshing_merge_close_vertices'))
        # print(ms.filter_parameter_values('meshing_remove_t_vertices'))
        # print(ms.filter_parameter_values('meshing_close_holes'))
        # print(ms.filter_parameter_values('meshing_decimation_quadric_edge_collapse'))
        # mlmesh.compact()

        mlmesh = ms.current_mesh()
        V = mlmesh.vertex_matrix()
        T = mlmesh.face_matrix()
        self.tmesh = trimesh.Trimesh(vertices=V, faces=T)

    def clear_visual(self):
        self.tmesh = trimesh.Trimesh(vertices=self.tmesh.vertices, faces=self.tmesh.faces)

    def texture2vertexColors(self):
        if hasattr(self.tmesh.visual, 'uv'):
            colors = self.tmesh.visual.material.to_color(self.tmesh.visual.uv)
            vis = trimesh.visual.ColorVisuals(mesh=self.tmesh, vertex_colors=colors)
            self.tmesh.visual = vis
        # else:
            # raise ValueError("Mesh does not have UV coordinates!")

    def export_trimesh(self, ext='.ply', filename=None):
        if filename is None:
            filename = self.filebase+ext
        print('  exporting', filename)
        self.tmesh.export(filename)

    def export_scene(self, convex=False):
        with open(self.filebase+'.g', 'w', encoding='utf-8') as fil:
            if self.inertiaIsDiagonal:
                if convex:
                    fil.write(f'obj: {{ X:[0., 0., 1.], mesh_decomp: <{self.filebase}.h5>, mass: {self.tmesh.center_mass.tolist()}, inertia: {np.diagonal(self.tmesh.moment_inertia).tolist()} }}\n')
            else:
                fil.write(f'obj: {{ X:[0., 0., 12.], mass: {self.tmesh.center_mass.tolist()}, inertia: {self.tmesh.moment_inertia.reshape([9]).tolist()} }}\n')
            fil.write(f'obj_mesh (obj): {{ mesh: <{self.filebase}.h5> }}\n')
            #fil.write(f'obj_points (obj): {{ mesh_points: <{self.filebase}.h5>, color: [1 1 0], size: [2.] }}\n')
            return self.filebase+'.g'

    def createPoints(self):
        self.pts, faces = trimesh.sample.sample_surface(self.tmesh, 20000)
        self.normals = self.tmesh.face_normals[faces]
        #bary = trimesh.triangles.points_to_barycentric(self.mesh.triangles[faces], pts)
        #normals = trimesh.unitize((self.mesh.vertex_normals[self.mesh.faces[faces]] *
        #                          trimesh.unitize(bary).reshape((-1, 3, 1))).sum(axis=1))
    

    def createDecomposition(self, method='coacd', threshold=0.05, max_parts=-1, max_part_vertices=64, seed=0, **params):
        """convex decomposition of the mesh; sets decomp_vertices/faces/parts, which export_h5 writes to the decomp/ group
        (parts = start index of each part in decomp_vertices, as rai's Mesh::cvxParts)
        method: 'coacd' (CoACD) or 'vhacd' (V-HACD, via trimesh and vhacdx)
        threshold: CoACD's concavity threshold -- smaller gives more and tighter parts
        max_parts: maximal number of parts (-1: no limit)
        max_part_vertices: maximal vertices per part (-1: no limit) -- rai scans all vertices of a part per distance query
        params: further arguments for coacd.run_coacd or for V-HACD (e.g. resolution)"""
        if self.tmesh is None or len(self.tmesh.faces)==0:
            raise ValueError(f'cannot decompose a mesh without faces [{self.filebase}]')
        if not self.tmesh.is_watertight:
            print(f'  WARNING: mesh is not closed (watertight) -- decomposition will likely give hollow, thin parts;'
                  f' close it first, e.g. with repair_trimesh() or repair_meshlab() [{self.filebase}]')

        if method=='coacd':
            import coacd
            coacd.set_log_level('error')
            parts = coacd.run_coacd(coacd.Mesh(self.tmesh.vertices, self.tmesh.faces),
                                    threshold=threshold, max_convex_hull=max_parts,
                                    decimate=max_part_vertices>0, max_ch_vertex=max(max_part_vertices, 4), # CoACD only caps vertices when decimating
                                    seed=seed, **params)
        elif method=='vhacd':
            if max_parts>0: params.setdefault('maxConvexHulls', max_parts)
            if max_part_vertices>0: params.setdefault('maxNumVerticesPerCH', max_part_vertices)
            parts = [(p.vertices, p.faces) for p in self.tmesh.convex_decomposition(**params)]
        else:
            raise ValueError(f'unknown decomposition method "{method}" (use "coacd" or "vhacd")')

        if len(parts)==0:
            raise RuntimeError(f'{method} returned no convex parts [{self.filebase}]')

        starts = np.cumsum([0] + [len(V) for V, _ in parts])
        self.decomp_vertices = np.concatenate([np.asarray(V) for V, _ in parts])
        self.decomp_faces = np.concatenate([np.asarray(T) + s for (_, T), s in zip(parts, starts)])
        self.decomp_parts = starts[:-1]
        self.decomp_colors = [0,255,255]  # fixed blue for now
        self.decomp_cores, self.decomp_radii = None, None  # set by sweepDecomposition

    def getDecompositionParts(self):
        """the decomposition as a list of (vertices, faces) per part, faces indexing the part's own vertices"""
        ends = list(self.decomp_parts[1:]) + [len(self.decomp_vertices)]
        parts = []
        for s, e in zip(self.decomp_parts, ends):
            faces = self.decomp_faces[(self.decomp_faces[:,0]>=s) & (self.decomp_faces[:,0]<e)]
            parts.append((self.decomp_vertices[s:e], faces - s))
        return parts

    def getDecompositionCores(self):
        """per part (core vertices, radius): after sweepDecomposition the swept parts, else the parts with radius 0"""
        if getattr(self, 'decomp_cores', None) is None:
            return [(V, 0.) for V, _ in self.getDecompositionParts()]
        return list(zip(self.decomp_cores, self.decomp_radii))

    def decompositionDeviation(self, n_surface=6000, n_part=400):
        """per part, how far the (swept) part falls short of / sticks out of the mesh surface, see decomposition_deviation"""
        return decomposition_deviation(self.tmesh, [swept_points(V, r) for V, r in self.getDecompositionCores()],
                                       n_surface, n_part)

    def sweepDecomposition(self, min_radius=.002, min_thickness=0.):
        """give each convex part a radius r and shrink it to a core, so that core + r (rai's ssCvx shape) covers the mesh
        surface the part stands for, sticking out as little as possible. Sets decomp_cores and decomp_radii, which
        export_decomp_yml (and export_decomp_stl) write; the parts themselves, and so export_h5, stay unchanged.
        min_radius is in mesh units (.002 = 2mm for a mesh in m, as makeMeshesSSCvx(radius=.002) in sgrl).
        Per part, with `inward` = how far the part falls short of the surface (decompositionDeviation) and `rho` = its
        inscribed radius:
          r = max(min(min_radius, rho), inward) -- at least min_radius for smooth gradients and robust collision queries
              (thin parts: at most half their thickness), and enough to reach the surface where the part falls short
          s = min(r - inward, rho)              -- the shrink: as Configuration::makeMeshesSSCvx, each vertex of the
              part's hull moves s along its vertex normal (normalized sum of the adjacent unit triangle normals),
              but at most half the way to the opposite side, so the core stays inside the part (thin V-HACD parts)
        Each core vertex lies at most s from its part vertex, so core + r contains the part grown by r - s >= inward:
        the surface stays covered. The core lies inside the part, so core + r sticks out at most r beyond the part;
        on flat faces r - s, at corners less (cube: .42 r).
        min_thickness: drop parts flatter than this (mesh units), along an axis of the frame. CoACD can leave flat chips (mug:
        two parts .01mm thick): they get a radius of about zero, which rai's collision queries handle badly, and they
        cover nothing their neighbours don't. Check decompositionDeviation afterwards."""
        parts = [V for V, _ in self.getDecompositionParts() if np.ptp(V, axis=0).min() >= min_thickness]
        inward, _ = decomposition_deviation(self.tmesh, parts)
        self.decomp_cores, radii = [], []
        for V, d in zip(parts, inward):
            rho = inscribed_radius(V)
            r = max(min(min_radius, rho), d)
            self.decomp_cores.append(shrink_vertex_normals(V, min(r - d, rho)))
            radii.append(r)
        self.decomp_radii = np.array(radii)

    def export_decomp_yml(self, filename=None, name='obj', visual=None, scale=1., color=[.6, .6, .6]):
        """write the swept decomposition (after sweepDecomposition) as a rai scene file: a frame `name` with the visual
        mesh (no contact), and one child frame `name_<i>` per part with rai's ssCvx shape -- core inline, radius as size --
        and contact. Load it with C.addFile; several instances: `Prefix: "a_"` + `Include: <file.yml>` in a scene, then
        `Edit a_obj: { X: [...] }`. Needs no rai extension (unlike the H5 decomp/ group, which addH5Object loads with
        radius 0).
        visual: mesh file for the display, relative to the yml (default: the loaded file); scale: mesh units -> m
        (.001 for a mesh in mm; the visual is then written scaled as <filebase>_visual.ply -- rai's `meshscale` scales
        the mesh cached for the file, so two instances would scale it twice); returns the file name"""
        if getattr(self, 'decomp_cores', None) is None:
            raise RuntimeError('call sweepDecomposition() first: the yml holds core + radius per part')
        if filename is None:
            filename = self.filebase + '.yml'
        if scale!=1.:
            visual = self.filebase + '_visual.ply'
            self.tmesh.copy().apply_scale(scale).export(visual)
        elif visual is None:
            visual = getattr(self, 'file', self.filebase + '.h5')
        visual = os.path.relpath(visual, os.path.dirname(os.path.abspath(filename)))
        with open(filename, 'w', encoding='utf-8') as fil:
            fil.write(f'## {len(self.decomp_cores)} convex parts (core + radius) of {os.path.basename(visual)}, written by MeshTool.export_decomp_yml\n')
            # simulate: rai's PhysX ignores contact, it would make the opaque visual a collider and fill the object
            fil.write(f'{name}: {{ mesh: <{visual}>, color: {list(color)}, contact: 0, simulate: false }}\n')
            for i, (V, r) in enumerate(self.getDecompositionCores()):
                core = np.round(scale*np.asarray(V), 7).ravel().tolist()
                fil.write(f'{name}_{i} ({name}): {{ shape: ssCvx, size: [{scale*r:.7g}], core: {core}, contact: 1 }}\n')
        print(f'  exported {len(self.decomp_cores)} parts to {filename}')
        return filename

    def export_decomp_stl(self, filebase=None):
        """write each convex part as its own <filebase>_part<i>.stl, e.g. for MuJoCo, which needs one mesh file per geom;
        after sweepDecomposition the swept part (core + radius, ball approximated by 162 directions); returns the file names"""
        if filebase is None:
            filebase = self.filebase
        files = []
        for i, ((V, T), (core, r)) in enumerate(zip(self.getDecompositionParts(), self.getDecompositionCores())):
            filename = f'{filebase}_part{i:03d}.stl'
            part = trimesh.Trimesh(vertices=V, faces=T, process=False) if r<=0 else trimesh.convex.convex_hull(swept_points(core, r))
            part.export(filename)
            files.append(filename)
        print(f'  exported {len(files)} parts to {filebase}_part*.stl')
        return files

    def createDecomposition_lowlevel(self):
        ### create decomposition
        ret = os.system('ry-meshTool.sh ' + self.filebase+'.mesh' + ' -decomp -hide -quiet'
                        ' && mv z.arr ' + self.filebase+'.decomp' )
        if ret>0:
            print('  --- decomposition failed --- return:', ret)
            self.failed=True
            return

        ### load decomposition
        with open(self.filebase+'.decomp', 'r') as fil:
            decomp = yaml.safe_load(fil)
        self.decomp_vertices = conv_tuple_arr(decomp['V'])
        self.decomp_faces = conv_tuple_arr(decomp['T'])
        self.decomp_colors = conv_tuple_arr(decomp['C'])
        self.decomp_parts = conv_tuple_arr(decomp['cvxParts'])

    def export_h5(self, filename=None, without_colors=False, inertia=False):
        if filename is None:
            filename = self.filebase+'.h5'
        print('  exporting', filename)
        with h5py.File(filename, 'w') as fil:
            fil.create_dataset('mesh/vertices', data=self.tmesh.vertices, dtype='float32')
            assert self.tmesh.faces.shape[1]==3, 'can only export triangle meshes'
            if(self.tmesh.vertices.shape[0]<65535):
                fil.create_dataset('mesh/faces', data=self.tmesh.faces, dtype='uint16')
            else:
                fil.create_dataset('mesh/faces', data=self.tmesh.faces, dtype='uint32')
            
            if hasattr(self.tmesh.visual, 'vertex_colors') and not without_colors:
                colors = np.asarray(self.tmesh.visual.vertex_colors)[:,0:3]
                fil.create_dataset('mesh/colors', data=colors, dtype='uint8')

            if hasattr(self.tmesh.visual, 'uv') and not without_colors:
                texCoords = self.tmesh.visual.uv.copy()
                texCoords[:, 1] = 1 - texCoords[:, 1]
                fil.create_dataset('mesh/textureCoords', data=texCoords, dtype='float32')

                if hasattr(self, 'textureFile'):
                    file = np.frombuffer(self.textureFile.encode(), dtype=np.int8)
                    file = np.append(file, [0])
                    fil.create_dataset('mesh/textureFile', data=file, dtype='int8')
                else:
                    if hasattr(self.tmesh.visual.material, 'baseColorTexture'):
                        img = self.tmesh.visual.material.baseColorTexture
                    else:
                        img = self.tmesh.visual.material.image
                    if img is not None:
                        texImg = 255.*np.asanyarray(img.convert("RGB"))
                        fil.create_dataset('mesh/textureImg', data=texImg, dtype='uint8')

            if hasattr(self, 'pts') and self.pts.shape[1]==3:
                fil.create_dataset('points/vertices', data=self.pts, dtype='float32')
                fil.create_dataset('points/normals', data=self.normals, dtype='float32')

            if hasattr(self, 'decomp_vertices') and self.decomp_vertices.shape[1]==3:
                fil.create_dataset('decomp/vertices', data=self.decomp_vertices, dtype='float32')
                assert self.decomp_faces.shape[0]<65535
                fil.create_dataset('decomp/faces', data=self.decomp_faces, dtype='uint16')
                if not without_colors:
                    fil.create_dataset('decomp/colors', data=self.decomp_colors, dtype='uint8')
                assert self.decomp_parts.shape[ 0]<65535
                fil.create_dataset('decomp/parts', data=self.decomp_parts, dtype='uint16')

            if inertia:
                fil.create_dataset('inertia/mass', data=[self.tmesh.mass], dtype='float32')
                fil.create_dataset('inertia/com', data=self.tmesh.center_mass, dtype='float32')
                if self.inertiaIsDiagonal:
                    fil.create_dataset('inertia/tensor', data=np.diagonal(self.tmesh.moment_inertia), dtype='float32')
                else:
                    fil.create_dataset('inertia/tensor', data=self.tmesh.moment_inertia, dtype='float32')
            fil.create_dataset('geo/centroid', data=self.tmesh.centroid, dtype='float32')
            fil.create_dataset('geo/bounds', data=self.tmesh.bounds, dtype='float32')
        
    def load_h5(self, file):
        print('=== file: ', file)
        self.filebase = os.path.splitext(file)[0]
        path, _ = os.path.split(file)
        with h5py.File(file, 'r') as fil:
            V = fil['mesh/vertices'][()]
            T = fil['mesh/faces'][()]
            if 'mesh/colors' in fil:
                C = fil['mesh/colors'][()]
            else:
                C = None

            texture = None
            texImage = None
            if 'mesh/textureFile' in fil:
                self.textureFile = fil['mesh/textureFile'][()]
                self.textureFile = ''.join([chr(i) for i in self.textureFile])[:-1] #cut the last embedding zero
                print(self.textureFile)
                texImage = Image.open(os.path.join(path, self.textureFile))
                material = trimesh.visual.texture.SimpleMaterial(image=texImage)
            if 'mesh/textureImg' in fil:
                texImage = fil['mesh/textureImg'][()]
                material = trimesh.visual.texture.SimpleMaterial(image=texImage)
            if 'mesh/textureCoords' in fil and texImage is not None:
                uv = fil['mesh/textureCoords'][()]
                uv[:, 1] = 1 - uv[:, 1]
                texture = trimesh.visual.TextureVisuals(uv=uv, image=texImage)

            if texture is None:
                self.tmesh = trimesh.Trimesh(vertices=V, faces=T, vertex_colors=C, process=True)
            else:
                self.tmesh = trimesh.Trimesh(vertices=V, faces=T, visual=texture, material=material, process=True)

                # colors = self.mesh.visual.material.to_color(self.mesh.visual.uv)
                # colors = mat.to_color(uv)
                # vis = trimesh.visual.ColorVisuals(mesh=self.mesh, vertex_colors=colors)
                # self.mesh.visual = vis


    def apply_texture(self, texture_path):
        try:
            texture_image = Image.open(texture_path)
            texture = trimesh.visual.TextureVisuals(image=texture_image, uv=self.tmesh.visual.uv)
            self.tmesh.visual = texture
            
            # texture = np.array(texture_image).astype(float) / 255.0
            # if texture.shape[-1] == 3:
            #     alpha = np.ones((texture.shape[0], texture.shape[1], 1))
            #     texture = np.concatenate([texture, alpha], axis=-1)
            
            # if not hasattr(self.mesh.visual, 'uv'):
            #     raise ValueError("Mesh does not have UV coordinates!")
            
            # uv_coords = self.mesh.visual.uv
            # uv_coords_copy = uv_coords.copy()
            # uv_coords_copy[:, 1] = 1 - uv_coords_copy[:, 1]
            
            # pixel_coords = (uv_coords_copy * [texture.shape[1] - 1, texture.shape[0] - 1]).astype(int)
            # vertex_colors = texture[pixel_coords[:, 1], pixel_coords[:, 0]]
            
            # self.mesh.visual = trimesh.visual.ColorVisuals(mesh=self.mesh, vertex_colors=vertex_colors)
        except Exception as e:
            print(texture_path, "is not a valid texture path or could not be applied to the mesh.", e)


    # def apply_scaling(self, tri_obj, scale):
    #     if scale != 1.0:
    #         print(scale)
    #         scaling_mat = scale * np.eye(4)
    #         scaling_mat[-1, -1] = 1.0
    #         tri_obj.apply_transform(scaling_mat)


    # def export_mesh(self, tri_obj, meshfile, ply_out, transformInertia, cvxDecomp):
    #     tri_obj.export(ply_out)
    #     print(f"Converted {meshfile}")
    #     M = MeshHelper(ply_out)
    #     if transformInertia:
    #         self.pose = M.transformInertia()
    #     if cvxDecomp:
    #         M.createDecomposition()
    #     M.export_h5(meshfile[:-3]+'h5', inertia=False)


    # def obj2ply(self, ply_out: str, scale: float=1.0, texture_path: str="none", transformInertia = False, cvxDecomp = False) -> bool:
    #     tri_obj = self.mesh
    #     if hasattr(tri_obj.visual, 'to_color'):
    #         if texture_path == "none":
    #             tri_obj.visual = tri_obj.visual.to_color()
    #         else:
    #             self.apply_texture(tri_obj, texture_path)
            
    #     elif hasattr(tri_obj.visual, 'vertex_colors'):
    #         print("Mesh already has vertex colors.")
        
    #     else:
    #         print(f"Failed on {tri_obj}")
    #         return False
        
    #     self.apply_scaling(tri_obj, scale)
    #     self.export_mesh(tri_obj, self.file, ply_out, transformInertia, cvxDecomp)
        
    #     return True

def shrink_vertex_normals(V, s, stay_inside=True):
    """the shrink of Configuration::makeMeshesSSCvx: vertices of the hull of V, each moved s against its vertex normal
    (normalized sum of the unit normals of the adjacent hull triangles).
    stay_inside: each vertex moves at most half the way to the opposite side of the hull along its normal, so the core
    stays inside the hull (at the tip of a thin part, moving s would carry the vertex out through the other side).
    Every vertex still moves at most s. stay_inside=False is exactly makeMeshesSSCvx.
    The hull is rai's own (qhull via Frame.setConvexMesh): the vertex normals depend on how flat faces are split into
    triangles, and trimesh's hull splits them differently (up to 3mm different cores at s = 5mm)."""
    import robotic as ry
    C = ry.Config()
    f = C.addFrame('hull').setConvexMesh(np.asarray(V, dtype=float))
    H = trimesh.Trimesh(f.getMeshPoints(), f.getMeshTriangles(), process=False)
    Vn = np.zeros_like(H.vertices)
    np.add.at(Vn, H.faces.ravel(), np.repeat(H.face_normals, 3, axis=0))
    Vn /= np.linalg.norm(Vn, axis=1, keepdims=True)
    s = np.full(len(Vn), float(s))
    if stay_inside:
        # moving x = v - t*n stays behind face f (n_f.x <= b_f) while t <= (b_f - n_f.v) / -(n_f.n), for faces with n_f.n < 0
        N, b = H.face_normals, np.einsum('ij,ij->i', H.face_normals, H.triangles[:, 0])
        approach = -(Vn @ N.T)
        room = b[None, :] - H.vertices @ N.T
        exit = np.where(approach > 1e-12, room/np.where(approach > 1e-12, approach, 1.), np.inf).min(axis=1)
        s = np.minimum(s, .5*exit)
    return H.vertices - s[:, None]*Vn

def inscribed_radius(V):
    """radius of the largest ball inside the hull of V (Chebyshev centre, a linear program)"""
    from scipy.optimize import linprog
    from scipy.spatial import ConvexHull
    E = ConvexHull(V).equations  # n.x + d <= 0 inside, |n| = 1
    res = linprog(np.r_[np.zeros(3), -1.], A_ub=np.c_[E[:, :3], np.ones(len(E))], b_ub=-E[:, 3],
                  bounds=[(None, None)]*3 + [(0, None)])
    return res.x[3]

def swept_points(V, r, subdivisions=2):
    """points whose hull is the hull of V swept by a ball of radius r (ball approximated by an icosphere's vertices)"""
    if r<=0:
        return np.asarray(V)
    ball = trimesh.creation.icosphere(subdivisions=subdivisions, radius=r).vertices
    return (np.asarray(V)[:, None, :] + ball[None, :, :]).reshape(-1, 3)

def decomposition_deviation(mesh, parts, n_surface=6000, n_part=400):
    """per part (given as points; the part is their hull), in mesh units: (inward, outward)
    inward[i]: how far part i falls short of the mesh surface -- the largest distance from a sampled mesh surface point
      to part i, over the surface points nearest to part i (0 where a part covers the surface). The nearest part is
      found by the largest violated half-space, a lower bound, so inward is conservative (never too small).
    outward[i]: how far part i sticks out -- the largest distance outside the mesh over part i's vertices and samples.
    Both need a closed mesh for inside/outside (trimesh.proximity.signed_distance: >0 inside, <0 outside; needs rtree)."""
    hulls = [trimesh.convex.convex_hull(V) for V in parts]
    S, _ = trimesh.sample.sample_surface(mesh, n_surface, seed=0)
    bound = np.stack([np.einsum('ijk,jk->ij', S[:, None, :] - h.triangles[None, :, 0, :], h.face_normals).max(axis=1)
                      for h in hulls], axis=1)
    nearest = bound.argmin(axis=1)
    inward, outward = np.zeros(len(parts)), np.zeros(len(parts))
    for i, h in enumerate(hulls):
        sel = nearest == i
        if sel.any():
            inward[i] = np.maximum(-trimesh.proximity.signed_distance(h, S[sel]), 0.).max()
        P = np.vstack([h.vertices, trimesh.sample.sample_surface(h, n_part, seed=0)[0]])
        outward[i] = np.maximum(-trimesh.proximity.signed_distance(mesh, P), 0.).max()
    return inward, outward

def timeout(signum, frame):
    raise Exception("timeout handler")

def get_sdf(mesh, N=30):
    #scale_mesh(mesh, .1)
    # get bounds
    bounds = mesh.bounds.copy()
    size = bounds[1] - bounds[0]
    # enlarge by 10%
    bounds[0] = bounds[0] - .1 * size
    bounds[1] = bounds[1] + .1 * size
    size = bounds[1] - bounds[0]
    # decide on a voxel size
    voxelSize = 1. / (N * np.power(np.prod(size), -1. / 3))
    gridDim = (size / voxelSize).astype(int) + 2
    # change bounds[1] to be on the grid
    bounds[1] = bounds[0] + voxelSize * (gridDim - 1)
    print('  sdf voxel:', voxelSize, 'dim:', gridDim, 'mem:', np.prod(gridDim))
    # create grid
    x_range = np.linspace(bounds[0, 0], bounds[1, 0], num=gridDim[0])
    y_range = np.linspace(bounds[0, 1], bounds[1, 1], num=gridDim[1])
    z_range = np.linspace(bounds[0, 2], bounds[1, 2], num=gridDim[2])
    grid = np.stack(np.meshgrid(x_range, y_range, z_range, indexing='ij'), axis=-1)
    # get sdf
    #sdf = -mesh.nearest.signed_distance(grid).reshape(gridDim)
    sdf = np.empty(gridDim)
    for z in range(0, sdf.shape[2]):
        print('\r  slice', z, end=' ', flush=True)
        sdf[:,:,z] = -mesh.nearest.signed_distance(grid[:,:,z,:].reshape(-1, 3)).reshape(gridDim[:2])
    print('- done')
    #scale_mesh(mesh, 10.)
    #bounds *= 10.
    return [sdf, bounds]

def display_sdf(sdf):
    ax = plt.subplot()
    cax = plt.axes([0.85, 0.1, 0.075, 0.8])
    for z in range(0, sdf.shape[2]):
        print(z)
        print(sdf[:, :, z])
        im = ax.imshow(sdf[:, :, z])
        plt.colorbar(im, cax=cax)
        plt.pause(.2)


        
