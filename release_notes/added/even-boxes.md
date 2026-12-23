gpui: Add `Window::set_even_boxes`, which rounds the sizes of boxes to an even
number of physical pixels so that centered content has the same distance to
both sides at every scale factor, `Window::box_length` to place content by
those sizes, `WindowTextSystem::set_middle` to center text by its letters
instead of the ascent and descent of its fonts, and `Window::layout_boxes` to
check a layout.
