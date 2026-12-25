gpui: Add `Window::record_inspector_tree` and `Window::inspector_tree`, which
list the elements of the last frame for an inspector. The window is drawn once
more when they change, so that the inspector shows the current ones.
`Window::inspect` selects an element, `Window::highlight_in_inspector` outlines
a part of the window, and `Inspector::reset_active_element` undoes edits to the
selected element's style. Custom elements can change their name in the tree with
`Element::inspector_kind`.
