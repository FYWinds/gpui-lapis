gpui_renderer_d3d11: Effect layers that grow from frame to frame reuse and replace
their textures. An opening animation could allocate dozens of them, several
hundred megabytes in a large window.
