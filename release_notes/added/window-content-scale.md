gpui: Add `Window::set_content_scale` to zoom everything inside of a window
without changing its bounds, `Window::display_scale_factor` for the scale of
the display alone, and `Window::set_min_size`. Supported on Windows.
