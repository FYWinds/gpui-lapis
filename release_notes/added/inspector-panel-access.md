gpui: Add `Window::inspector`, `Window::inspector_width` and
`Inspector::stop_picking`. The inspector's panel receives mouse events while an
element is being picked, and elements that fill the window are picked last.
