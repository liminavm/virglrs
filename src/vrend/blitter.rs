// SPDX-License-Identifier: MIT
// Copyright © 2026 Gustavo Noronha Silva

//! The shader blitter: a blit no framebuffer blit can do, done as a textured quad.
//!
//! `glBlitFramebuffer` reads a framebuffer's storage and writes another's. That is the wrong
//! operation whenever the two ends disagree about what their storage *means* -- an X-channel
//! format whose alpha is a texture swizzle rather than a stored byte, an IOSurface-backed BGRA
//! texture whose red and blue arrive the other way round, a colourspace one end converts and the
//! other does not. Each of those is a per-texel function, so it belongs in a fragment shader, and
//! this module is that shader plus the one quad it runs on.
//!
//! It renders in its own GL context, shared with the renderer's, exactly as the C's does. That is
//! not an implementation detail to tidy away: the blit sets a program, a framebuffer, a vertex
//! array, a viewport and the depth state, and doing that in the calling sub-context would
//! invalidate every piece of state the draw path tracks. A separate context means the caller's
//! state is untouched and its dirty masks stay true. The caller's context is made current again
//! before the blit returns, because the commands after a `BLIT` in the same batch do not ask.
//!
//! The C's blit context is a file-scope static; here it hangs off the renderer root and is built
//! on the first blit that needs it.

use std::collections::HashMap;

use super::features::{Feature, Features};
use super::gl::gles::*;
use super::gl::{
    BoundProgram, BufferName, FramebufferName, GLenum, GLint, GLsizei, Gl, ProgramName, ShaderName,
    TextureName, TextureUnit, VertexArrayName,
};
use super::pipe::{Swizzle, TexFilter, TextureTarget};
use super::proto::Format;
use super::shader::{Dialect, sampler_return_conv, sampler_type_conv};
use super::transfer;
use super::{egl, tgsi};
use crate::vrend::egl::{Version, Winsys};

/// The vertex the quad is drawn from: a clip-space position and a texture coordinate, eight
/// floats, which is also the stride the attribute pointers are set with.
const FLOATS_PER_VERTEX: usize = 8;
const VERTICES: usize = 4;

/// `VS_PASSTHROUGH_GL`.
const VS_PASSTHROUGH_GL: &str = "#version 130\n\
// Blitter\n\
in vec4 arg0;\n\
in vec4 arg1;\n\
out vec4 tc;\n\
void main() {\n\
\x20  gl_Position = arg0;\n\
\x20  tc = arg1;\n\
}\n";

/// `VS_PASSTHROUGH_GLES`.
const VS_PASSTHROUGH: &str = "#version 310 es\n\
// Blitter\n\
precision mediump float;\n\
in vec4 arg0;\n\
in vec4 arg1;\n\
out vec4 tc;\n\
void main() {\n\
\x20  gl_Position = arg0;\n\
\x20  tc = arg1;\n\
}\n";

/// Two-plane YUV to RGBA, BT.601 limited range.
///
/// The matrix and the range are the C's, and the C's are its CPU converter's, so a composite
/// target reads the same whichever path filled it. Nothing better is available to pick from: the
/// guest's colourspace hint never reaches the host, so a target is converted by one rule and
/// that rule has to be the one already in use.
///
/// Luma is an R8 plane and chroma an RG8 one, so `.r` and `.rg` are the samples themselves; the
/// half-resolution chroma is upsampled by the texture's own `LINEAR` filter, at the same
/// coordinates.
const YUV_FRAGMENT: &str = "#version 310 es\n\
// Blitter\n\
precision mediump float;\n\
uniform sampler2D luma;\n\
uniform sampler2D chroma;\n\
in vec4 tc;\n\
out vec4 FragColor;\n\
void main() {\n\
\x20  float c = texture(luma, tc.xy).r - 16.0 / 255.0;\n\
\x20  vec2 uv = texture(chroma, tc.xy).rg - vec2(0.5);\n\
\x20  float d = uv.x;\n\
\x20  float e = uv.y;\n\
\x20  FragColor = vec4(clamp(1.1643 * c + 1.5977 * e, 0.0, 1.0),\n\
\x20                   clamp(1.1643 * c - 0.3906 * d - 0.8125 * e, 0.0, 1.0),\n\
\x20                   clamp(1.1643 * c + 2.0156 * d, 0.0, 1.0),\n\
\x20                   1.0);\n\
}\n";

/// `FS_FUNC_COL_SRGB_DECODE`.
const SRGB_DECODE: &str = "cvec4 srgb_decode(cvec4 col) {\n\
\x20  vec3 temp = vec3(col.rgb);\n\
\x20  bvec3 thresh = lessThanEqual(temp, vec3(0.04045));\n\
\x20  vec3 a = temp / vec3(12.92);\n\
\x20  vec3 b = pow((temp + vec3(0.055)) / vec3(1.055), vec3(2.4));\n\
\x20  return cvec4(clamp(mix(b, a, thresh), 0.0, 1.0), col.a);\n\
}\n";

/// `FS_FUNC_COL_SRGB_ENCODE`.
const SRGB_ENCODE: &str = "cvec4 srgb_encode(cvec4 col) {\n\
\x20  vec3 temp = vec3(col.rgb);\n\
\x20  bvec3 thresh = lessThanEqual(temp, vec3(0.0031308));\n\
\x20  vec3 a = temp * vec3(12.92);\n\
\x20  vec3 b = (vec3(1.055) * pow(temp, vec3(1.0 / 2.4))) - vec3(0.055);\n\
\x20  return cvec4(mix(b, a, thresh), col.a);\n\
}\n";

/// What a blit asks of the shader. Every field the shader's text depends on is here and nothing
/// else, so two blits sharing a key share a program and two that do not cannot collide.
///
/// The C packs the same fields into a `uint64_t` through a bitfield union, because its hash table
/// takes a `u64` key. Nothing here needs that, and the packing is where a widened enum would
/// silently start aliasing.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct ProgramKey {
    /// Whether this blit writes a colour. A depth-writing blit is a different program with a
    /// different output -- `gl_FragDepth` rather than a draw buffer -- so it is the first thing
    /// the key distinguishes, and none of the colour fields below say anything when it is false.
    color: bool,
    manual_srgb_decode: bool,
    manual_srgb_encode: bool,
    target: TextureTarget,
    /// The source's sample count, as the resource carries it -- not the count the shader loops
    /// over, which is 1 for an integer format. Both are needed: the loop count is what the text
    /// says, and the raw count is what distinguishes two resolves that resolve differently.
    num_samples: u32,
    src_format: Format,
    /// `None` is the identity, which emits no swizzle snippet at all.
    swizzle: Option<[Swizzle; 4]>,
}

/// The GL objects a blit runs on, and the programs built for the keys seen so far.
pub struct Blitter {
    ctx: egl::Context,
    vao: VertexArrayName,
    vbo: BufferName,
    fbo: FramebufferName,
    vs: ShaderName,
    /// The GLSL the blit shaders are written in: the C's `#version 130` on a desktop host, whose
    /// 1D and rectangle textures are real and need their own samplers, `310 es` on GLES.
    dialect: Dialect,
    programs: HashMap<ProgramKey, ProgramName>,
    /// The two-plane YUV program, built on the first composite conversion. Not in `programs`:
    /// it answers to nothing a [`ProgramKey`] describes -- two sources rather than one, a fixed
    /// identity quad, no swizzle and no colourspace -- and a key with a field for it would carry
    /// that field through every ordinary blit.
    yuv: Option<ProgramName>,
}

/// One end of the quad in the destination's pixels, or the source's texels.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Point {
    pub x: i32,
    pub y: i32,
}

/// Why a blit the blitter was handed did not happen. Never a guest fault -- the guest's blit was
/// legal, and this is the host coming up short.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Unserved {
    /// The driver refused the shader or the link, which it has already been told about.
    NoProgram,
    /// Attaching the destination needs a feature this host lacks.
    NoFeature(Feature),
}

/// One blit, with every end already resolved: the textures to sample and render into, the
/// rectangles in each, and what the shader must do between them.
///
/// The caller assembles this from the resources and the wire's `BLIT`, which is the boundary that
/// knows the truth about both. Nothing here is a handle the blitter would have to look up, and
/// nothing is a size that could disagree with the thing it measures -- `src_w`/`src_h` are the
/// source's extent *at `src_level`*, taken once.
pub struct Job {
    pub src: TextureName,
    /// The GL target the source texture is bound with.
    pub src_gl_target: GLenum,
    /// The gallium target, which is what the sampler's declaration and the layer arithmetic read.
    pub src_target: TextureTarget,
    pub src_w: u32,
    pub src_h: u32,
    pub src_level: u32,
    pub src_samples: u32,
    /// The format the shader samples as: the one the BLIT named for its source, whose table entry
    /// decides the sampler's return type.
    pub src_format: Format,
    /// `vrend_set_tex_param`: the table swizzle the source's format is stored with, set on the
    /// texture object because that is where GL keeps it.
    pub src_table_swizzle: Option<[Swizzle; 4]>,
    /// Whether to re-assert `GL_TEXTURE_SRGB_DECODE_EXT`, in case stale state disabled it.
    pub set_srgb_decode: bool,
    pub filter: TexFilter,
    pub src_box: (Point, i32, i32),
    pub src_z: i32,
    /// The depth of the source *box*: how many slices this blit reads.
    pub src_depth: i32,
    /// The depth of the source *texture* at `src_level`, which is what a 3D texture's layer
    /// coordinate is normalised by. Not the same number as `src_depth`, and dividing by that one
    /// makes a sub-range blit sample the wrong slices.
    pub src_texture_depth: u32,

    /// Whether this blit writes a colour. The C's `blit_depth`, negated: both ends of the blit
    /// carry depth and the guest asked for the Z channel. It decides the program, and it is a
    /// separate fact from `dst_attachment` -- one is about the formats the BLIT names, the other
    /// about the format the destination RESOURCE was made with.
    pub color: bool,
    pub dst: TextureName,
    pub dst_gl_target: GLenum,
    /// Where the destination hangs on the blitter's framebuffer: colour, depth, or both. The C
    /// reads it off the destination resource inside `vrend_fb_bind_texture_id`; the blitter here
    /// holds no resources, so the caller resolves it once and passes the answer.
    pub dst_attachment: GLenum,
    pub dst_w: u32,
    pub dst_h: u32,
    pub dst_level: u32,
    pub dst_layer: i32,
    pub dst_box: (Point, i32, i32),
    pub dst_depth: i32,

    /// What the fragment shader does to a sampled texel, or `None` for the identity.
    pub swizzle: Option<[Swizzle; 4]>,
    pub manual_srgb_decode: bool,
    pub manual_srgb_encode: bool,
    /// `Some` only where the host has sRGB write control; then it is whether to enable it.
    pub framebuffer_srgb: Option<bool>,
    /// `glScissor`'s x, y, width, height.
    pub scissor: Option<[GLint; 4]>,
}

/// `vrend_set_tex_param`, which sets on the source *texture object* what a sampler object cannot
/// carry: the format's stored swizzle, and the level range the fetch is confined to. Returns what
/// each parameter held before, for [`restore_tex_param`].
///
/// The object is often not the blitter's to change. A blit whose source format is the resource's
/// samples the resource's own texture, and so does every sampler view with the identity swizzle
/// and the full level range -- whose bind wrote its range there, and is skipped when the same view
/// is set into the same slot again. Left behind, the blit's `BASE_LEVEL`/`MAX_LEVEL` confine the
/// next draw through such a view to the level the blit read. So every parameter is read before it
/// is written, from the one list that writes it, and nothing written here can be missed on the way
/// back.
fn set_tex_param(gl: &Gl, job: &Job) -> Vec<(GLenum, GLint)> {
    let t = job.src_gl_target;
    let mut params = Vec::with_capacity(12);
    if let Some(sw) = job.src_table_swizzle {
        for (i, s) in sw.iter().enumerate() {
            params.push((GL_TEXTURE_SWIZZLE_R + i as GLenum, gl_swizzle(*s)));
        }
    }
    if job.set_srgb_decode && job.src_samples < 1 {
        params.push((GL_TEXTURE_SRGB_DECODE_EXT, GL_DECODE_EXT as GLint));
    }
    if job.src_samples < 1 {
        for wrap in [GL_TEXTURE_WRAP_S, GL_TEXTURE_WRAP_T, GL_TEXTURE_WRAP_R] {
            params.push((wrap, GL_CLAMP_TO_EDGE as GLint));
        }
    }
    params.push((GL_TEXTURE_BASE_LEVEL, job.src_level as GLint));
    params.push((GL_TEXTURE_MAX_LEVEL, job.src_level as GLint));
    if job.src_samples < 1 {
        let f = if job.filter == TexFilter::Nearest { GL_NEAREST } else { GL_LINEAR } as GLint;
        params.push((GL_TEXTURE_MAG_FILTER, f));
        params.push((GL_TEXTURE_MIN_FILTER, f));
    }
    params
        .into_iter()
        .map(|(name, value)| {
            let prior = gl.get_tex_parameter_i(t, name);
            gl.tex_parameter_i(t, name, value);
            (name, prior)
        })
        .collect()
}

/// Put back what [`set_tex_param`] found on the source texture, in the reverse of the order it was
/// written, with the source still bound.
fn restore_tex_param(gl: &Gl, target: GLenum, prior: &[(GLenum, GLint)]) {
    for (name, value) in prior.iter().rev() {
        gl.tex_parameter_i(target, *name, *value);
    }
}

/// `to_gl_swizzle`.
fn gl_swizzle(s: Swizzle) -> GLint {
    (match s {
        Swizzle::X => GL_RED,
        Swizzle::Y => GL_GREEN,
        Swizzle::Z => GL_BLUE,
        Swizzle::W => GL_ALPHA,
        Swizzle::Zero => GL_ZERO,
        Swizzle::One => GL_ONE,
    }) as GLint
}

/// `vrend_set_vertex_param`: the two attributes of the passthrough vertex shader, both reading
/// the one interleaved buffer.
fn set_vertex_param(gl: &Gl, prog: ProgramName) {
    let stride = (FLOATS_PER_VERTEX * 4) as GLsizei;
    for (name, offset) in [("arg0", 0u32), ("arg1", 16)] {
        let Some(loc) = gl.get_attrib_location(prog, name) else {
            continue;
        };
        gl.vertex_attrib_pointer(loc, 4, GL_FLOAT, false, stride, offset);
        gl.enable_vertex_attrib_array_at(loc);
    }
}

/// The vertex buffer's bytes. GL wants the floats as the host stores them, and a `&[f32]` cannot
/// become a `&[u8]` without unsafe -- which this module does not have and does not need for
/// thirty-two floats.
fn vertex_bytes(
    floats: &[f32; FLOATS_PER_VERTEX * VERTICES],
) -> [u8; FLOATS_PER_VERTEX * VERTICES * 4] {
    let mut out = [0u8; FLOATS_PER_VERTEX * VERTICES * 4];
    for (i, f) in floats.iter().enumerate() {
        out[i * 4..i * 4 + 4].copy_from_slice(&f.to_ne_bytes());
    }
    out
}

impl Blitter {
    /// Bring the blit context up: its own GL context sharing the renderer's objects, and the one
    /// vertex array, buffer, framebuffer and passthrough vertex shader every blit reuses.
    ///
    /// Leaves its own context current -- the caller is switching to it anyway.
    pub fn open(
        winsys: &Winsys,
        gl: &Gl,
        version: Version,
        share: &egl::Context,
    ) -> Result<Blitter, egl::EglError> {
        let ctx = winsys.create_context(version, Some(share))?;
        winsys.make_current(&ctx)?;
        let vao = gl.gen_vertex_array();
        let vbo = gl.gen_buffer();
        let fbo = gl.gen_framebuffer();
        let dialect = if gl.api().is_gles() { Dialect::Es } else { Dialect::Core };
        let vs = gl.create_shader(GL_VERTEX_SHADER).expect("the driver makes a vertex shader");
        let vs_source = if dialect == Dialect::Es { VS_PASSTHROUGH } else { VS_PASSTHROUGH_GL };
        gl.compile_shader(vs, vs_source).expect("the blitter's passthrough shader compiles");
        gl.bind_vertex_array(Some(vao));
        gl.bind_buffer(GL_ARRAY_BUFFER, Some(vbo));
        // The C's desktop blit context writes sRGB targets encoded unless a blit says otherwise.
        if dialect == Dialect::Core {
            gl.enable(GL_FRAMEBUFFER_SRGB);
        }
        Ok(Blitter { ctx, vao, vbo, fbo, vs, dialect, programs: HashMap::new(), yuv: None })
    }

    pub fn context(&self) -> &egl::Context {
        &self.ctx
    }

    /// `vrend_renderer_blit_gl`: draw the quad, once per destination layer.
    ///
    /// The caller has made this blitter's context current and resolved every end of the blit into
    /// [`Job`]; this touches nothing the caller owns but the two textures the job names.
    pub fn run(
        &mut self,
        gl: &Gl,
        features: &Features,
        bound: &mut BoundProgram,
        job: &Job,
    ) -> Result<(), Unserved> {
        let key = ProgramKey {
            color: job.color,
            manual_srgb_decode: job.manual_srgb_decode,
            manual_srgb_encode: job.manual_srgb_encode,
            target: job.src_target,
            num_samples: job.src_samples,
            src_format: job.src_format,
            swizzle: job.swizzle,
        };
        let prog = self.program(gl, bound, key).ok_or(Unserved::NoProgram)?;
        let (src0, src1, dst0, dst1) =
            bounded_points(job.src_w, job.src_h, job.src_box, job.dst_box);
        gl.use_program(bound, Some(prog));
        gl.bind_vertex_array(Some(self.vao));
        gl.bind_framebuffer(GL_FRAMEBUFFER, Some(self.fbo));
        gl.draw_buffers(&[GL_COLOR_ATTACHMENT0]);
        gl.bind_texture(job.src_gl_target, Some(job.src));
        let prior = set_tex_param(gl, job);
        set_vertex_param(gl, prog);
        // `set_dsa_write_depth_keep_stencil`: the quad must not be depth-tested away by whatever
        // the destination happens to carry.
        gl.disable(GL_STENCIL_TEST);
        gl.enable(GL_DEPTH_TEST);
        gl.depth_func(GL_ALWAYS);
        gl.depth_mask(true);
        match job.scissor {
            Some([x, y, w, h]) => {
                gl.scissor(x, y, w, h);
                gl.enable(GL_SCISSOR_TEST);
            }
            None => gl.disable(GL_SCISSOR_TEST),
        }
        if let Some(on) = job.framebuffer_srgb {
            if on {
                gl.enable(GL_FRAMEBUFFER_SRGB);
            } else {
                gl.disable(GL_FRAMEBUFFER_SRGB);
            }
        }
        // The viewport is the whole destination level; the quad's clip-space corners carry the
        // rectangle, so a scaled blit is a smaller quad rather than a smaller viewport.
        gl.viewport(0, 0, job.dst_w as GLsizei, job.dst_h as GLsizei);
        let normalized = job.src_gl_target != GL_TEXTURE_RECTANGLE && job.src_samples < 1;
        let mut vertices = [0f32; FLOATS_PER_VERTEX * VERTICES];
        // Not `?`: a refused attachment still owes the source its parameters back.
        let mut outcome = Ok(());
        for dst_z in 0..job.dst_depth {
            // The layer sampled for this destination slice, at the middle of the source's share
            // of it -- what the C's dst2src_scale and dst_offset compute.
            let scale = job.src_depth as f32 / job.dst_depth as f32;
            let offset = ((job.src_depth - 1) as f32 - (job.dst_depth - 1) as f32 * scale) * 0.5;
            let src_z = (dst_z as f32 + offset) * scale;
            // The box's first layer or slice, and this one counted from it. The C attaches a
            // layered destination at the first layer for every slice, and a 3D one from slice 0
            // whatever the box says.
            let layer = job.dst_layer + dst_z;
            if let Err(feature) = transfer::attach_texture(
                gl,
                features,
                job.dst_gl_target,
                job.dst,
                job.dst_attachment,
                job.dst_level as GLint,
                Some(layer),
            ) {
                outcome = Err(Unserved::NoFeature(feature));
                break;
            }
            let coord = texcoords(normalized, job.src_w, job.src_h, src0, src1);
            let pos = quad_positions(job.dst_w, job.dst_h, dst0, dst1);
            let tex = quad_texcoords(coord);
            let layer_coord = job.src_z as f32 + src_z;
            for i in 0..VERTICES {
                let v = &mut vertices[i * FLOATS_PER_VERTEX..(i + 1) * FLOATS_PER_VERTEX];
                v[0] = pos[i][0];
                v[1] = pos[i][1];
                v[2] = 0.0;
                v[3] = 1.0;
                v[4] = tex[i][0];
                v[5] = tex[i][1];
                v[6] = 0.0;
                v[7] = 0.0;
                match job.src_target {
                    TextureTarget::Texture3d => {
                        v[6] = layer_coord / job.src_texture_depth.max(1) as f32
                    }
                    TextureTarget::Array1d => v[5] = layer_coord,
                    TextureTarget::Array2d => v[6] = layer_coord,
                    // A cube is sampled by direction: the face's corner becomes the vector that
                    // points at it, and a cube array's layer names the face and the cube both.
                    TextureTarget::Cube | TextureTarget::CubeArray => {
                        let layer = layer_coord as u32;
                        v[4..7].copy_from_slice(&cube_direction(layer % 6, tex[i]));
                        if job.src_target == TextureTarget::CubeArray {
                            v[7] = (layer / 6) as f32;
                        }
                    }
                    _ => {}
                }
            }
            gl.bind_buffer(GL_ARRAY_BUFFER, Some(self.vbo));
            gl.buffer_data(GL_ARRAY_BUFFER, &vertex_bytes(&vertices), GL_STATIC_DRAW);
            gl.draw_arrays(GL_TRIANGLE_FAN, 0, VERTICES as GLsizei);
        }
        gl.use_program(bound, None);
        gl.framebuffer_texture_2d(GL_DEPTH_STENCIL_ATTACHMENT, GL_TEXTURE_2D, None, 0);
        gl.framebuffer_texture_2d(GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, None, 0);
        gl.bind_texture(job.src_gl_target, Some(job.src));
        restore_tex_param(gl, job.src_gl_target, &prior);
        gl.bind_texture(job.src_gl_target, None);
        outcome
    }

    /// `vrend_renderer_convert_planes_gl`: a composite target's two planes into its base texture.
    ///
    /// A composite view samples the planar format whole and lands on the resource's own RGBA
    /// texture, which nothing on the decode path fills -- delivery puts pixels in the surface
    /// planes. So the planes are converted here, on the GPU, and the caller decides when: see
    /// the resource's conversion state.
    ///
    /// The quad is the identity, both in position and in texture coordinates, because row 0 of
    /// the planes is row 0 of the base texture and that is how the guest's view addresses both.
    /// The chroma plane is half resolution and is sampled at the same coordinates, so the
    /// texture's `LINEAR` filter is what upsamples it -- not an incidental parameter.
    pub fn convert_planes(
        &mut self,
        gl: &Gl,
        bound: &mut BoundProgram,
        dst: TextureName,
        dst_w: u32,
        dst_h: u32,
        planes: [TextureName; 2],
    ) -> Result<(), Unserved> {
        let prog = self.yuv_program(gl, bound).ok_or(Unserved::NoProgram)?;
        gl.use_program(bound, Some(prog));
        gl.bind_vertex_array(Some(self.vao));
        gl.bind_framebuffer(GL_FRAMEBUFFER, Some(self.fbo));
        gl.framebuffer_texture_2d(GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, Some(dst), 0);
        gl.framebuffer_texture_2d(GL_DEPTH_STENCIL_ATTACHMENT, GL_TEXTURE_2D, None, 0);
        gl.draw_buffers(&[GL_COLOR_ATTACHMENT0]);

        let status = gl.check_framebuffer_status();
        if status != GL_FRAMEBUFFER_COMPLETE {
            eprintln!(
                "[virglrs] vrend: the composite target's base texture will not take a \
                 framebuffer (0x{status:x}); its planes stay unconverted"
            );
            gl.framebuffer_texture_2d(GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, None, 0);
            gl.use_program(bound, None);
            return Err(Unserved::NoProgram);
        }

        for (unit, plane) in planes.iter().enumerate() {
            gl.active_texture(TextureUnit::at(unit as u32));
            gl.bind_texture(GL_TEXTURE_2D, Some(*plane));
        }

        // Every piece of state the draw depends on, named rather than inherited: the blitter's
        // ordinary path leaves depth testing on, and this pass has no depth buffer to test
        // against.
        gl.disable(GL_SCISSOR_TEST);
        gl.disable(GL_DEPTH_TEST);
        gl.disable(GL_STENCIL_TEST);
        gl.disable(GL_BLEND);
        gl.color_mask([true, true, true, true]);
        gl.viewport(0, 0, dst_w as GLsizei, dst_h as GLsizei);

        let pos = quad_positions(
            dst_w,
            dst_h,
            Point { x: 0, y: 0 },
            Point { x: dst_w as i32, y: dst_h as i32 },
        );
        let tex = quad_texcoords([0.0, 0.0, 1.0, 1.0]);
        let mut vertices = [0f32; FLOATS_PER_VERTEX * VERTICES];
        for i in 0..VERTICES {
            let v = &mut vertices[i * FLOATS_PER_VERTEX..(i + 1) * FLOATS_PER_VERTEX];
            v[0] = pos[i][0];
            v[1] = pos[i][1];
            v[3] = 1.0;
            v[4] = tex[i][0];
            v[5] = tex[i][1];
        }
        set_vertex_param(gl, prog);
        gl.bind_buffer(GL_ARRAY_BUFFER, Some(self.vbo));
        gl.buffer_data(GL_ARRAY_BUFFER, &vertex_bytes(&vertices), GL_STATIC_DRAW);
        gl.draw_arrays(GL_TRIANGLE_FAN, 0, VERTICES as GLsizei);

        for unit in (0..planes.len()).rev() {
            gl.active_texture(TextureUnit::at(unit as u32));
            gl.bind_texture(GL_TEXTURE_2D, None);
        }
        gl.use_program(bound, None);
        gl.framebuffer_texture_2d(GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, None, 0);
        Ok(())
    }

    /// The YUV program, built and cached on first use.
    fn yuv_program(&mut self, gl: &Gl, bound: &mut BoundProgram) -> Option<ProgramName> {
        if let Some(p) = self.yuv {
            return Some(p);
        }
        let fs = gl.create_shader(GL_FRAGMENT_SHADER)?;
        if let Err(log) = gl.compile_shader(fs, YUV_FRAGMENT) {
            eprintln!("[virglrs] vrend: the YUV fragment shader failed to compile: {log}");
            gl.delete_shader(fs);
            return None;
        }
        let prog = gl.create_program()?;
        gl.attach_shader(prog, self.vs);
        gl.attach_shader(prog, fs);
        let linked = gl.link_program(prog);
        gl.delete_shader(fs);
        if let Err(log) = linked {
            eprintln!("[virglrs] vrend: the YUV program failed to link: {log}");
            gl.delete_program(bound, prog);
            return None;
        }
        // The sampler uniforms name texture units, and the units never change, so they are set
        // once here rather than per pass.
        gl.use_program(bound, Some(prog));
        for (name, unit) in [("luma", 0u32), ("chroma", 1)] {
            if let Some(loc) = gl.get_uniform_location(prog, name) {
                gl.uniform_1i(loc, TextureUnit::at(unit).uniform_value());
            }
        }
        gl.use_program(bound, None);
        self.yuv = Some(prog);
        Some(prog)
    }

    /// The program for this key, built and cached on first use. `None` when the shader would not
    /// compile or the program would not link, which is reported once by the caller.
    fn program(
        &mut self,
        gl: &Gl,
        bound: &mut BoundProgram,
        key: ProgramKey,
    ) -> Option<ProgramName> {
        if let Some(p) = self.programs.get(&key) {
            return Some(*p);
        }
        let source = fragment_source(key, self.dialect);
        let fs = gl.create_shader(GL_FRAGMENT_SHADER)?;
        if let Err(log) = gl.compile_shader(fs, &source) {
            eprintln!("[virglrs] vrend: the blitter's fragment shader failed to compile: {log}");
            eprintln!("{source}");
            gl.delete_shader(fs);
            return None;
        }
        let prog = gl.create_program()?;
        gl.attach_shader(prog, self.vs);
        gl.attach_shader(prog, fs);
        let linked = gl.link_program(prog);
        gl.delete_shader(fs);
        if let Err(log) = linked {
            eprintln!("[virglrs] vrend: the blitter's program failed to link: {log}");
            gl.delete_program(bound, prog);
            return None;
        }
        self.programs.insert(key, prog);
        Some(prog)
    }
}

/// `util_pipe_tex_to_tgsi_tex`, the subset a blit can name: the target the sampler is declared
/// with, which is the multisample spelling when the source carries samples.
fn tgsi_texture(target: TextureTarget, num_samples: u32) -> tgsi::Texture {
    use TextureTarget::*;
    match (target, num_samples > 1) {
        (Buffer, _) => tgsi::Texture::Buffer,
        (Texture1d, _) => tgsi::Texture::D1,
        (Texture2d, false) => tgsi::Texture::D2,
        (Texture2d, true) => tgsi::Texture::Msaa2d,
        (Texture3d, _) => tgsi::Texture::D3,
        (Cube, _) => tgsi::Texture::Cube,
        (Rect, _) => tgsi::Texture::Rect,
        (Array1d, _) => tgsi::Texture::Array1d,
        (Array2d, false) => tgsi::Texture::Array2d,
        (Array2d, true) => tgsi::Texture::Msaa2dArray,
        (CubeArray, _) => tgsi::Texture::CubeArray,
    }
}

/// `blit_get_swizzle`: the components of `tc` the fetch takes, and the integer coordinate type a
/// `texelFetch` needs. The bool is whether that type is an array one, which is the only thing
/// that decides which GLES header the shader gets.
fn coord_swizzle_and_type(
    target: tgsi::Texture,
    msaa: bool,
    depth: bool,
    dialect: Dialect,
) -> (&'static str, &'static str, bool) {
    use tgsi::Texture::*;
    let gles = dialect == Dialect::Es;
    match target {
        // `BLIT_USE_GLES | BLIT_USE_DEPTH`: GLES has no 1D sampler, so a depth 1D blit samples
        // the 2D one the shader declared and needs the second coordinate the colour path fakes
        // inline. This is the only thing depth changes about the coordinates.
        D1 if depth && gles => (".xy", "", false),
        Buffer | D1 => (".x", "", false),
        Msaa2d if msaa => (".xy", "ivec2", false),
        Msaa2d => (".xy", "", false),
        // A 1D array is 2D on GLES, its layer the third coordinate; on desktop it is the second.
        Array1d if gles => (".xyz", "", false),
        Array1d => (".xy", "", false),
        D2 | Rect => (".xy", "", false),
        Msaa2dArray if msaa => (".xyz", "ivec3", true),
        Msaa2dArray | Shadow1d | Shadow2d | Shadow1dArray | ShadowRect | D3 | Cube | Array2d => {
            (".xyz", "", false)
        }
        ShadowCube | Shadow2dArray | ShadowCubeArray | CubeArray => ("", "", false),
        Unknown => (".xy", "", false),
    }
}

/// `vec4_type_for_tgsi_ret`.
fn vec4_type(ret: tgsi::ReturnType) -> &'static str {
    match ret {
        tgsi::ReturnType::Sint => "ivec4",
        tgsi::ReturnType::Uint => "uvec4",
        _ => "vec4",
    }
}

/// `tgsi_ret_for_format`.
fn return_type_for(format: Format) -> tgsi::ReturnType {
    let desc = format.describe();
    if desc.is_some_and(|d| d.is_pure_uint()) {
        tgsi::ReturnType::Uint
    } else if desc.is_some_and(|d| d.is_pure_sint()) {
        tgsi::ReturnType::Sint
    } else {
        tgsi::ReturnType::Unorm
    }
}

/// `create_dest_swizzle_snippet`: the expression that reorders a sampled texel into the
/// destination's channel order.
///
/// The swizzle names, for each destination channel, which *source* channel it reads. The shader
/// needs the inverse -- for each output channel, where it comes from -- so this inverts the map,
/// and a channel nothing maps to is 0 in the colours and 1 in the alpha. A channel named twice
/// keeps its first claimant, which is the C's rule and matters only for a swizzle the format
/// table cannot produce.
pub fn dest_swizzle_snippet(swizzle: [Swizzle; 4]) -> String {
    let mut inverse: [Option<usize>; 4] = [None; 4];
    for (i, s) in swizzle.iter().enumerate() {
        let c = *s as usize;
        if c > 3 {
            continue;
        }
        if inverse[c].is_none() {
            inverse[c] = Some(i);
        }
    }
    let mut out = String::new();
    for (i, from) in inverse.iter().enumerate() {
        match from {
            Some(c) => out.push_str(&format!("texel.{}", "rgba".as_bytes()[*c] as char)),
            None if i < 3 => out.push_str("0.0f"),
            None => out.push_str("1.0f"),
        }
        if i < 3 {
            out.push_str(", ");
        }
    }
    out
}

/// `blit_build_frag_depth`: the fragment shader a depth-writing blit runs.
///
/// None of the colour shader's machinery applies -- no return-type conversion, no destination
/// swizzle, no sRGB -- because the one channel that exists goes to `gl_FragDepth`, and a depth
/// has no colourspace. The header is the C's plain `HEADER_GLES` or `HEADER_GL`, which differ
/// from the colour path's `FS_HEADER_*` only in the extension line this shader never needs.
fn depth_fragment_source(tex: tgsi::Texture, msaa: bool, dialect: Dialect) -> String {
    let (coord, fetch_type, is_array) = coord_swizzle_and_type(tex, msaa, true, dialect);
    let sampler = sampler_type_conv(dialect, tex).unwrap_or("2D");
    if dialect == Dialect::Core {
        // `HEADER_GL` with `FS_TEXFETCH_DS_BODY` / `FS_TEXFETCH_DS_MSAA_BODY`.
        return if msaa {
            format!(
                "#version 130\n// Blitter\n#extension GL_ARB_texture_multisample : enable\n\
                 uniform sampler{sampler} samp;\nin vec4 tc;\nvoid main() {{\n   gl_FragDepth = \
                 float(texelFetch(samp, {fetch_type}(tc{coord}), 0).x);\n}}\n"
            )
        } else {
            format!(
                "#version 130\n// Blitter\nuniform mediump sampler{sampler} samp;\nin vec4 tc;\n\
                 void main() {{\n   gl_FragDepth = float(texture(samp, tc{coord}).x);\n}}\n"
            )
        };
    }
    let header = if msaa && is_array {
        "#version 310 es\n// Blitter\n#extension GL_OES_texture_storage_multisample_2d_array: \
         require\nprecision mediump float;\n"
    } else {
        "#version 310 es\n// Blitter\nprecision mediump float;\n"
    };
    // A multisample source has no `texture`, so the C reads sample 0 and does not average the
    // way the colour path does: a depth is a position, and the mean of two positions is a third
    // one that neither sample saw.
    let body = if msaa {
        format!(
            "void main() {{\n   gl_FragDepth = float(texelFetch(samp, \
             {fetch_type}(tc{coord}), 0).x);\n}}\n"
        )
    } else {
        format!("void main() {{\n   gl_FragDepth = float(texture(samp, tc{coord}).x);\n}}\n")
    };
    format!("{header}uniform mediump sampler{sampler} samp;\nin vec4 tc;\n{body}")
}

/// The fragment shader for a key, as the C's `blit_build_frag_tex_col` prints it in `dialect`.
pub fn fragment_source(key: ProgramKey, dialect: Dialect) -> String {
    let tex = tgsi_texture(key.target, key.num_samples);
    let msaa = key.num_samples > 1;
    if !key.color {
        return depth_fragment_source(tex, msaa, dialect);
    }
    let ret = return_type_for(key.src_format);
    // The C loops over every sample only where averaging them means something: an integer format
    // has no meaningful average, so it reads one.
    let loop_samples =
        if msaa && ret == tgsi::ReturnType::Unorm { key.num_samples } else { u32::from(msaa) };
    let (coord, fetch_type, is_array) = coord_swizzle_and_type(tex, msaa, false, dialect);
    let sampler = sampler_type_conv(dialect, tex).unwrap_or("2D");
    let prefix = sampler_return_conv(ret);
    let cvec4 = vec4_type(ret);
    // The C always prints the snippet, identity included -- `info->swizzle` is an array and its
    // "no swizzle" value is {0,1,2,3}, not a null pointer. `None` here is that same identity, kept
    // apart in the key only so two spellings of it cannot make two programs.
    let texel = dest_swizzle_snippet(key.swizzle.unwrap_or([
        Swizzle::X,
        Swizzle::Y,
        Swizzle::Z,
        Swizzle::W,
    ]));
    let decode_fn = if key.manual_srgb_decode { SRGB_DECODE } else { "" };
    let encode_fn = if key.manual_srgb_encode { SRGB_ENCODE } else { "" };
    let decode = if key.manual_srgb_decode { "srgb_decode" } else { "" };
    let encode = if key.manual_srgb_encode { "srgb_encode" } else { "" };
    // `FS_HEADER_GLES` / `FS_HEADER_GLES_MS_ARRAY`: the multisample-array sampler is an extension
    // even where the rest of 3.1 is core, and the `%s` the C passes for the extension line is
    // empty for every other shader.
    let header = match dialect {
        // `FS_HEADER_GL`, whose `%s` is the extension a multisample or cube-array sampler needs
        // in GLSL 1.30.
        Dialect::Core if msaa => {
            "#version 130\n// Blitter\n#extension GL_ARB_texture_multisample : enable\n"
        }
        Dialect::Core if matches!(tex, tgsi::Texture::CubeArray) => {
            "#version 130\n// Blitter\n#extension GL_ARB_texture_cube_map_array : require\n"
        }
        Dialect::Core => "#version 130\n// Blitter\n",
        Dialect::Es if msaa && is_array => {
            "#version 310 es\n// Blitter\n#extension GL_OES_texture_storage_multisample_2d_array: \
             require\n\nprecision mediump float;\n"
        }
        Dialect::Es => "#version 310 es\n// Blitter\n\nprecision mediump float;\n",
    };
    let body = if msaa {
        format!(
            "void main() {{\n   const int num_samples = {loop_samples};\n   cvec4 texel = \
             cvec4(0);\n   for (int i = 0; i < num_samples; ++i) \n      texel += \
             decode(texelFetch(samp, {fetch_type}(tc{coord}), i));\n   texel = texel / \
             cvec4(num_samples);\n   FragColor = encode(cvec4({texel}));\n}}\n"
        )
    } else if tex == tgsi::Texture::D1 && dialect == Dialect::Es {
        // GLES has no 1D sampler, so the C samples the 2D one it declared at the middle of the
        // one row that exists.
        format!(
            "void main() {{\n   cvec4 texel = decode(texture(samp, vec2(tc{coord}, 0.5)));\n   \
             FragColor = encode(cvec4({texel}));\n}}\n"
        )
    } else {
        format!(
            "void main() {{\n   cvec4 texel = decode(cvec4(texture(samp, tc{coord})));\n   \
             FragColor = encode(cvec4({texel}));\n}}\n"
        )
    };
    format!(
        "{header}#define cvec4 {cvec4}\n{decode_fn}\n{encode_fn}\n#define decode {decode}\n\
         #define encode {encode}\nuniform mediump {prefix}sampler{sampler} samp;\nin vec4 tc;\n\
         out cvec4 FragColor;\n{body}"
    )
}

/// `calc_delta_for_bound`: how far `v` must move to land inside `[0, max]`.
pub fn delta_for_bound(v: i32, max: i32) -> i32 {
    if v < 0 {
        -v
    } else if v > max {
        -(v - max)
    } else {
        0
    }
}

/// `blitter_set_points`: the source and destination rectangles, with the source clamped into the
/// texture it reads and the destination moved by the same fraction.
///
/// A guest may name a source box that runs off the texture. Sampling it would read whatever
/// `GL_CLAMP_TO_EDGE` gives back and stretch it across the destination; the C instead pulls the
/// source rectangle back inside and shortens the destination in proportion, so the pixels that
/// exist land where they would have.
pub fn bounded_points(
    src_w: u32,
    src_h: u32,
    src: (Point, i32, i32),
    dst: (Point, i32, i32),
) -> (Point, Point, Point, Point) {
    let (src0, src_width, src_height) = src;
    let (dst0, dst_width, dst_height) = dst;
    let max_x = src_w as i32 - 1;
    let max_y = src_h as i32 - 1;
    // Whether a point's bound is inclusive depends on which way the blit reads: for a flipped
    // box the first point is the exclusive end and the second the inclusive one.
    let x_excl = i32::from(src_width < 0);
    let y_excl = i32::from(src_height < 0);
    let s0 = Point {
        x: delta_for_bound(src0.x, max_x + x_excl),
        y: delta_for_bound(src0.y, max_y + y_excl),
    };
    let s1 = Point {
        x: delta_for_bound(src0.x + src_width, max_x + 1 - x_excl),
        y: delta_for_bound(src0.y + src_height, max_y + 1 - y_excl),
    };
    let scale_x = dst_width as f32 / src_width as f32;
    let scale_y = dst_height as f32 / src_height as f32;
    (
        Point { x: src0.x + s0.x, y: src0.y + s0.y },
        Point { x: src0.x + src_width + s1.x, y: src0.y + src_height + s1.y },
        // A source pulled in by a few texels moves a destination stretched far enough by more
        // than an `i32` holds; the cast saturates, and so does the sum, which leaves every
        // destination that fits exactly where the C puts it.
        Point {
            x: dst0.x.saturating_add((s0.x as f32 * scale_x) as i32),
            y: dst0.y.saturating_add((s0.y as f32 * scale_y) as i32),
        },
        Point {
            x: (dst0.x + dst_width).saturating_add((s1.x as f32 * scale_x) as i32),
            y: (dst0.y + dst_height).saturating_add((s1.y as f32 * scale_y) as i32),
        },
    )
}

/// `blitter_set_rectangle`: the destination rectangle as clip-space positions.
pub fn quad_positions(dst_w: u32, dst_h: u32, p0: Point, p1: Point) -> [[f32; 2]; 4] {
    let x = |v: i32| v as f32 / dst_w as f32 * 2.0 - 1.0;
    let y = |v: i32| v as f32 / dst_h as f32 * 2.0 - 1.0;
    [[x(p0.x), y(p0.y)], [x(p1.x), y(p0.y)], [x(p1.x), y(p1.y)], [x(p0.x), y(p1.y)]]
}

/// `get_texcoords`: the source rectangle as texture coordinates, normalised unless the source is
/// a multisample texture, whose fetches are by texel.
pub fn texcoords(normalized: bool, w: u32, h: u32, p0: Point, p1: Point) -> [f32; 4] {
    if normalized {
        [
            p0.x as f32 / w as f32,
            p0.y as f32 / h as f32,
            p1.x as f32 / w as f32,
            p1.y as f32 / h as f32,
        ]
    } else {
        [p0.x as f32, p0.y as f32, p1.x as f32, p1.y as f32]
    }
}

/// `util_map_texcoords2d_onto_cubemap`: a normalised coordinate on cube face `face` (GL's order,
/// +X first) as the direction that samples that texel.
fn cube_direction(face: u32, [s, t]: [f32; 2]) -> [f32; 3] {
    let (sc, tc) = (2.0 * s - 1.0, 2.0 * t - 1.0);
    match face {
        0 => [1.0, -tc, -sc],
        1 => [-1.0, -tc, sc],
        2 => [sc, 1.0, tc],
        3 => [sc, -1.0, -tc],
        4 => [sc, -tc, 1.0],
        5 => [-sc, -tc, -1.0],
        _ => unreachable!("a cube has six faces, and {face} is not one"),
    }
}

/// `set_texcoords_in_vertices`: the four corners, in the triangle-fan order the quad is drawn in.
pub fn quad_texcoords(coord: [f32; 4]) -> [[f32; 2]; 4] {
    [[coord[0], coord[1]], [coord[2], coord[1]], [coord[2], coord[3]], [coord[0], coord[3]]]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(target_os = "macos")]
    /// A composite target's planes become the picture a composite view samples.
    ///
    /// The end-to-end oracle for the conversion: bytes into the surface's two planes, the pass
    /// over them, and RGBA read back out of the base texture. Nothing short of this checks the
    /// thing that matters -- that the shader reads luma from the luma plane and chroma from the
    /// chroma one, in BT.601 limited range. A wrong plane, a swapped chroma pair or a full-range
    /// matrix all draw something, and only the values say which.
    ///
    /// The anchors are the conversion's own: Y=16 with neutral chroma is black, because 16 is
    /// where limited range starts; Y=235 is white, because that is where it ends; and Y=128 is
    /// the grey in between, which a full-range matrix would put at 128 rather than 130.
    #[test]
    fn a_composite_target_reads_as_the_picture_its_planes_hold() {
        use super::super::egl::{Flavour, Winsys};
        use super::super::gl::gles::{
            GL_COLOR_ATTACHMENT0, GL_FRAMEBUFFER, GL_FRAMEBUFFER_COMPLETE, GL_RGBA, GL_RGBA8,
            GL_TEXTURE_2D, GL_UNSIGNED_BYTE,
        };

        let _display = crate::vrend::one_display_at_a_time();
        use crate::surface::Held;
        use crate::surface::{PlanarFormat, Surface};
        use crate::vrend::egl::Plane;
        use std::sync::Arc;

        const W: u32 = 64;
        const H: u32 = 64;

        let winsys = Winsys::open(Flavour::Gles).expect("the surfaceless display opens");
        let version = Version { major: 3, minor: 1 };
        let ctx = winsys.create_context(version, None).expect("a 3.1 context");
        winsys.make_current(&ctx).expect("current");
        let gl = Gl::new(winsys.procs(), crate::vrend::features::Api::Gles(30));

        // The base texture, as a composite target's own storage is: RGBA8, one level.
        let base = gl.gen_texture();
        gl.bind_texture(GL_TEXTURE_2D, Some(base));
        gl.tex_storage_2d(GL_TEXTURE_2D, 1, GL_RGBA8, W as GLsizei, H as GLsizei);
        gl.bind_texture(GL_TEXTURE_2D, None);

        let mut blitter =
            Blitter::open(&winsys, &gl, version, &ctx).expect("the blitter's context opens");

        let convert = |blitter: &mut Blitter, luma: u8| -> [u8; 4] {
            let surface =
                Surface::planar(W, H, PlanarFormat::BiPlanar420, None).expect("a surface");
            assert!(surface.fill_plane(0, luma), "the luma plane fills");
            // 128 in both chroma components is neutral: the picture is grey whatever Y is, so
            // any colour in the readback is the conversion's own doing.
            assert!(surface.fill_plane(1, 128), "the chroma plane fills");
            let surface: Arc<dyn Held> = Arc::new(surface);
            let planes = [Plane::Luma, Plane::ChromaPair].map(|which| {
                let image = winsys
                    .image_from_surface_plane(Arc::clone(&surface), which)
                    .expect("the driver imports the plane");
                let name = gl.gen_texture();
                gl.bind_texture(GL_TEXTURE_2D, Some(name));
                gl.egl_image_target_texture_2d(GL_TEXTURE_2D, &image);
                gl.tex_parameter_i(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR as GLint);
                gl.tex_parameter_i(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR as GLint);
                gl.bind_texture(GL_TEXTURE_2D, None);
                (name, image)
            });
            blitter
                .convert_planes(
                    &gl,
                    &mut BoundProgram::default(),
                    base,
                    W,
                    H,
                    [planes[0].0, planes[1].0],
                )
                .expect("the conversion runs");

            let fb = gl.gen_framebuffer();
            gl.bind_framebuffer(GL_FRAMEBUFFER, Some(fb));
            gl.framebuffer_texture_2d(GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, Some(base), 0);
            assert_eq!(gl.check_framebuffer_status(), GL_FRAMEBUFFER_COMPLETE, "renderable");
            let mut out = vec![0u8; (W * H) as usize * 4];
            assert!(
                gl.read_pixels(
                    0,
                    0,
                    W as GLsizei,
                    H as GLsizei,
                    GL_RGBA,
                    GL_UNSIGNED_BYTE,
                    &mut out
                ),
                "readback"
            );
            gl.bind_framebuffer(GL_FRAMEBUFFER, None);
            // Every pixel is the same colour -- the planes are flat -- so one is the answer and
            // the rest are the check that the whole quad was covered.
            let (pixels, _) = out.as_chunks::<4>();
            let first = pixels[0];
            for (i, px) in pixels.iter().enumerate() {
                assert_eq!(*px, first, "pixel {i} differs; the quad did not cover the target");
            }
            first
        };

        let near = |got: [u8; 4], want: [u8; 4], what: &str| {
            for c in 0..4 {
                let d = got[c].abs_diff(want[c]);
                assert!(d <= 2, "{what}: read {got:?}, expected about {want:?}");
            }
        };

        // Y=16 is the floor of limited range: black, not the dark grey full range would give.
        near(convert(&mut blitter, 16), [0, 0, 0, 255], "the black anchor");
        // Y=235 is the ceiling: white.
        near(convert(&mut blitter, 235), [255, 255, 255, 255], "the white anchor");
        // Mid grey. 130, not 128 -- which is what tells limited range from full.
        near(convert(&mut blitter, 128), [130, 130, 130, 255], "the mid-grey anchor");
    }

    /// A blit out of one level of its source leaves the source's level range as it found it.
    ///
    /// The blitter confines its fetch by writing `BASE_LEVEL`/`MAX_LEVEL` on the source texture
    /// object, and a same-format source is the resource's own texture -- the one a full-range
    /// sampler view samples, whose bind wrote its range there and is not repeated while the view
    /// stays bound. The range is set here as that bind sets it, and read back on the renderer's
    /// context after a blit out of level 1.
    #[test]
    fn a_blit_puts_back_the_level_range_it_confined_its_source_to() {
        use super::super::egl::Flavour;

        let _display = crate::vrend::one_display_at_a_time();
        const W: u32 = 64;

        let winsys = Winsys::open(Flavour::Gles).expect("the surfaceless display opens");
        let version = Version { major: 3, minor: 1 };
        let ctx = winsys.create_context(version, None).expect("a 3.1 context");
        winsys.make_current(&ctx).expect("current");
        let gl = Gl::new(winsys.procs(), crate::vrend::features::Api::Gles(30));
        let features = Features::probe(crate::vrend::features::Api::Gles(31), gl.extensions());

        let texture = |levels: GLsizei| {
            let name = gl.gen_texture();
            gl.bind_texture(GL_TEXTURE_2D, Some(name));
            gl.tex_storage_2d(GL_TEXTURE_2D, levels, GL_RGBA8, W as GLsizei, W as GLsizei);
            name
        };
        let src = texture(2);
        gl.tex_parameter_i(GL_TEXTURE_2D, GL_TEXTURE_BASE_LEVEL, 0);
        gl.tex_parameter_i(GL_TEXTURE_2D, GL_TEXTURE_MAX_LEVEL, 1);
        let dst = texture(1);
        gl.bind_texture(GL_TEXTURE_2D, None);

        let mut blitter =
            Blitter::open(&winsys, &gl, version, &ctx).expect("the blitter's context opens");
        winsys.make_current(blitter.context()).expect("the blitter's context is current");
        let rgba = Format::from_wire(67).expect("a format");
        assert_eq!(rgba.name(), "R8G8B8A8_UNORM");
        let half = W / 2;
        let job = Job {
            src,
            src_gl_target: GL_TEXTURE_2D,
            src_target: TextureTarget::Texture2d,
            src_w: half,
            src_h: half,
            src_level: 1,
            src_samples: 0,
            src_format: rgba,
            src_table_swizzle: None,
            set_srgb_decode: false,
            filter: TexFilter::Nearest,
            src_box: (Point { x: 0, y: 0 }, half as i32, half as i32),
            src_z: 0,
            src_depth: 1,
            src_texture_depth: 1,
            color: true,
            dst,
            dst_gl_target: GL_TEXTURE_2D,
            dst_attachment: GL_COLOR_ATTACHMENT0,
            dst_w: W,
            dst_h: W,
            dst_level: 0,
            dst_layer: 0,
            dst_box: (Point { x: 0, y: 0 }, W as i32, W as i32),
            dst_depth: 1,
            swizzle: None,
            manual_srgb_decode: false,
            manual_srgb_encode: false,
            framebuffer_srgb: None,
            scissor: None,
        };
        blitter.run(&gl, &features, &mut BoundProgram::default(), &job).expect("the blit runs");
        gl.finish();

        winsys.make_current(&ctx).expect("current");
        gl.bind_texture(GL_TEXTURE_2D, Some(src));
        assert_eq!(gl.get_tex_parameter_i(GL_TEXTURE_2D, GL_TEXTURE_BASE_LEVEL), 0, "base level");
        assert_eq!(gl.get_tex_parameter_i(GL_TEXTURE_2D, GL_TEXTURE_MAX_LEVEL), 1, "max level");
        gl.bind_texture(GL_TEXTURE_2D, None);
    }

    /// A 1D source is sampled through the sampler its flavour stores it as: a `sampler2D` over
    /// the one row GLES keeps it in, a `sampler1D` over desktop GL's real 1D texture. A GLES
    /// shader handed a desktop 1D texture samples nothing.
    #[test]
    fn a_1d_source_blits_through_the_sampler_its_flavour_declares() {
        use super::super::egl::Flavour;
        use crate::vrend::features::Api;

        let _display = crate::vrend::one_display_at_a_time();
        const W: u32 = 8;
        for (flavour, version, api) in [
            (Flavour::Gles, Version { major: 3, minor: 1 }, Api::Gles(31)),
            (Flavour::Gl, Version { major: 3, minor: 3 }, Api::Gl(33)),
        ] {
            let winsys = Winsys::open(flavour).expect("the surfaceless display opens");
            let ctx = winsys.create_context(version, None).expect("a context");
            winsys.make_current(&ctx).expect("current");
            let gl = Gl::new(winsys.procs(), api);
            let features = Features::probe(api, gl.extensions());
            let gl_target = if api.is_gles() { GL_TEXTURE_2D } else { GL_TEXTURE_1D };
            let texture = |pixel: [u8; 4]| {
                let name = gl.gen_texture();
                gl.bind_texture(gl_target, Some(name));
                gl.unpack_tight();
                let row: Vec<u8> = (0..W).flat_map(|_| pixel).collect();
                if api.is_gles() {
                    gl.tex_storage_2d(gl_target, 1, GL_RGBA8, W as GLsizei, 1);
                    let (f, t) = (GL_RGBA, GL_UNSIGNED_BYTE);
                    assert!(gl.tex_sub_image_2d(gl_target, 0, 0, 0, W as GLsizei, 1, f, t, &row));
                } else {
                    gl.tex_storage_1d(1, GL_RGBA8, W as GLsizei);
                    assert!(gl.tex_sub_image_1d(
                        0,
                        0,
                        W as GLsizei,
                        GL_RGBA,
                        GL_UNSIGNED_BYTE,
                        &row
                    ));
                }
                gl.bind_texture(gl_target, None);
                name
            };
            let src = texture([0xff, 0, 0, 0xff]);
            let dst = texture([0, 0, 0, 0]);
            gl.finish();

            let mut blitter =
                Blitter::open(&winsys, &gl, version, &ctx).expect("the blitter's context opens");
            winsys.make_current(blitter.context()).expect("the blitter's context is current");
            let rgba = Format::from_wire(67).expect("a format");
            let job = Job {
                src,
                src_gl_target: gl_target,
                src_target: TextureTarget::Texture1d,
                src_w: W,
                src_h: 1,
                src_level: 0,
                src_samples: 0,
                src_format: rgba,
                src_table_swizzle: None,
                set_srgb_decode: false,
                filter: TexFilter::Nearest,
                src_box: (Point { x: 0, y: 0 }, W as i32, 1),
                src_z: 0,
                src_depth: 1,
                src_texture_depth: 1,
                color: true,
                dst,
                dst_gl_target: gl_target,
                dst_attachment: GL_COLOR_ATTACHMENT0,
                dst_w: W,
                dst_h: 1,
                dst_level: 0,
                dst_layer: 0,
                dst_box: (Point { x: 0, y: 0 }, W as i32, 1),
                dst_depth: 1,
                swizzle: None,
                manual_srgb_decode: false,
                manual_srgb_encode: false,
                framebuffer_srgb: None,
                scissor: None,
            };
            blitter
                .run(&gl, &features, &mut BoundProgram::default(), &job)
                .unwrap_or_else(|e| panic!("{flavour:?}: the blit runs: {e:?}"));
            gl.finish();

            winsys.make_current(&ctx).expect("current");
            let fb = gl.gen_framebuffer();
            gl.bind_framebuffer(GL_FRAMEBUFFER, Some(fb));
            transfer::attach_texture(&gl, &features, gl_target, dst, GL_COLOR_ATTACHMENT0, 0, None)
                .expect("a 1D colour target attaches");
            let mut px = vec![0u8; W as usize * 4];
            assert!(gl.read_pixels(0, 0, W as GLsizei, 1, GL_RGBA, GL_UNSIGNED_BYTE, &mut px));
            assert!(
                px.as_chunks::<4>().0.iter().all(|p| *p == [0xff, 0, 0, 0xff]),
                "{flavour:?}: the blit carried the source: {px:?}"
            );
        }
    }

    #[test]
    fn an_identity_swizzle_reads_every_channel_where_it_lies() {
        use Swizzle::*;
        assert_eq!(dest_swizzle_snippet([X, Y, Z, W]), "texel.r, texel.g, texel.b, texel.a");
    }

    #[test]
    fn a_red_blue_swap_is_its_own_inverse() {
        use Swizzle::*;
        assert_eq!(dest_swizzle_snippet([Z, Y, X, W]), "texel.b, texel.g, texel.r, texel.a");
    }

    #[test]
    fn a_channel_nothing_maps_to_is_zero_in_colour_and_one_in_alpha() {
        use Swizzle::*;
        // What an X-channel format's table swizzle is: alpha comes from nowhere, so it is 1.
        assert_eq!(dest_swizzle_snippet([X, Y, Z, One]), "texel.r, texel.g, texel.b, 1.0f");
        // And a lone red, which is what a luminance format's swizzle inverts to.
        assert_eq!(dest_swizzle_snippet([X, X, X, One]), "texel.r, 0.0f, 0.0f, 1.0f");
    }

    #[test]
    fn a_point_inside_its_bound_does_not_move() {
        assert_eq!(delta_for_bound(0, 63), 0);
        assert_eq!(delta_for_bound(63, 63), 0);
        assert_eq!(delta_for_bound(-4, 63), 4);
        assert_eq!(delta_for_bound(70, 63), -7);
    }

    #[test]
    fn a_source_box_that_runs_off_the_texture_shortens_its_destination_with_it() {
        // A 64-wide source read from -8 to 56 into a 64-wide destination: the eight texels that
        // do not exist are dropped from both ends of the pair, not stretched.
        let (s0, s1, d0, d1) =
            bounded_points(64, 64, (Point { x: -8, y: 0 }, 64, 64), (Point { x: 0, y: 0 }, 64, 64));
        assert_eq!(s0, Point { x: 0, y: 0 });
        assert_eq!(s1, Point { x: 56, y: 64 });
        assert_eq!(d0, Point { x: 8, y: 0 });
        assert_eq!(d1, Point { x: 64, y: 64 });
    }

    #[test]
    fn a_blit_wholly_inside_its_source_is_the_box_it_was_given() {
        let (s0, s1, d0, d1) =
            bounded_points(64, 64, (Point { x: 0, y: 0 }, 64, 64), (Point { x: 0, y: 0 }, 32, 32));
        assert_eq!((s0, s1), (Point { x: 0, y: 0 }, Point { x: 64, y: 64 }));
        assert_eq!((d0, d1), (Point { x: 0, y: 0 }, Point { x: 32, y: 32 }));
    }

    #[test]
    fn the_quad_covers_the_whole_destination_in_clip_space() {
        let p = quad_positions(64, 64, Point { x: 0, y: 0 }, Point { x: 64, y: 64 });
        assert_eq!(p, [[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]]);
    }

    #[test]
    fn texcoords_are_normalised_except_for_a_multisample_source() {
        let p0 = Point { x: 0, y: 0 };
        let p1 = Point { x: 32, y: 64 };
        assert_eq!(texcoords(true, 64, 64, p0, p1), [0.0, 0.0, 0.5, 1.0]);
        assert_eq!(texcoords(false, 64, 64, p0, p1), [0.0, 0.0, 32.0, 64.0]);
    }

    #[test]
    fn a_depth_blit_writes_the_fragment_depth_and_nothing_else() {
        let src = depth_fragment_source(tgsi::Texture::D2, false, Dialect::Es);
        assert!(src.contains("gl_FragDepth = float(texture(samp, tc.xy).x);"), "{src}");
        // The colour shader's whole apparatus is absent, not merely unused: a depth has no
        // colourspace and no destination channels to reorder.
        for absent in ["FragColor", "srgb", "cvec4", "#define"] {
            assert!(!src.contains(absent), "{absent} in {src}");
        }
    }

    #[test]
    fn a_1d_depth_source_needs_the_second_coordinate_a_colour_one_fakes() {
        // GLES has no 1D sampler. The colour path declares a 2D one and writes the missing
        // coordinate into the call; the depth path takes it from the vertex instead, and this is
        // the only thing `BLIT_USE_DEPTH` changes about the coordinates.
        let es = Dialect::Es;
        assert_eq!(coord_swizzle_and_type(tgsi::Texture::D1, false, true, es).0, ".xy");
        assert_eq!(coord_swizzle_and_type(tgsi::Texture::D1, false, false, es).0, ".x");
        assert_eq!(coord_swizzle_and_type(tgsi::Texture::D2, false, true, es).0, ".xy");
    }

    #[test]
    fn a_multisample_depth_source_reads_one_sample_rather_than_averaging() {
        let src = depth_fragment_source(tgsi::Texture::Msaa2d, true, Dialect::Es);
        assert!(src.contains("texelFetch(samp, ivec2(tc.xy), 0)"), "{src}");
        assert!(!src.contains("num_samples"), "{src}");
    }
}
