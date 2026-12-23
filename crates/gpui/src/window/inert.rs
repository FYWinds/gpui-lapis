use crate::Window;

impl Window {
    /// Draws what `f` draws as something only to look at: for the pointer, the
    /// keyboard and assistive technology it is not there. Hitboxes, listeners,
    /// tooltips, cursors, tab stops and accessibility nodes are left out, and
    /// nothing takes the focus while it is drawn.
    ///
    /// Call it around both the prepaint and the paint of an element.
    pub fn with_inert<R>(&mut self, f: impl FnOnce(&mut Self) -> R) -> R {
        self.invalidator.debug_assert_paint_or_prepaint();
        let was_inert = std::mem::replace(&mut self.is_inert, true);
        let was_active = self.a11y.replace_active(false);
        let result = f(self);
        self.a11y.replace_active(was_active);
        self.is_inert = was_inert;
        result
    }

    pub(super) fn with_inert_if<R>(&mut self, inert: bool, f: impl FnOnce(&mut Self) -> R) -> R {
        if inert { self.with_inert(f) } else { f(self) }
    }
}

#[cfg(test)]
mod tests {
    use std::{cell::RefCell, rc::Rc};

    use crate::{
        AnyElement, App, Bounds, Context, Element, ElementId, FocusHandle, GlobalElementId,
        InspectorElementId, InteractiveElement as _, IntoElement, LayoutId, Modifiers,
        ParentElement as _, Pixels, Render, Role, SharedString, StatefulInteractiveElement as _,
        Styled as _, TestAppContext, Window, canvas, deferred, div, point, px, size,
    };

    struct Inert(AnyElement);

    impl Element for Inert {
        type RequestLayoutState = ();
        type PrepaintState = ();

        fn id(&self) -> Option<ElementId> {
            None
        }

        fn source_location(&self) -> Option<&'static std::panic::Location<'static>> {
            None
        }

        fn request_layout(
            &mut self,
            _: Option<&GlobalElementId>,
            _: Option<&InspectorElementId>,
            window: &mut Window,
            cx: &mut App,
        ) -> (LayoutId, ()) {
            (self.0.request_layout(window, cx), ())
        }

        fn prepaint(
            &mut self,
            _: Option<&GlobalElementId>,
            _: Option<&InspectorElementId>,
            _: Bounds<Pixels>,
            _: &mut (),
            window: &mut Window,
            cx: &mut App,
        ) {
            window.with_inert(|window| {
                self.0.prepaint(window, cx);
            });
        }

        fn paint(
            &mut self,
            _: Option<&GlobalElementId>,
            _: Option<&InspectorElementId>,
            _: Bounds<Pixels>,
            _: &mut (),
            _: &mut (),
            window: &mut Window,
            cx: &mut App,
        ) {
            window.with_inert(|window| self.0.paint(window, cx));
        }
    }

    /// Three buttons under each other. The last two are inert, and the last is
    /// deferred.
    struct Buttons {
        focus: [FocusHandle; 3],
        pressed: Rc<RefCell<Vec<&'static str>>>,
    }

    impl Render for Buttons {
        fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
            let button = |at: usize, name: &'static str| {
                let pressed = self.pressed.clone();
                div()
                    .id(name)
                    .role(Role::Button)
                    .aria_label(SharedString::from(name))
                    .track_focus(&self.focus[at])
                    .cursor_pointer()
                    .size(px(20.))
                    .on_click(move |_, _, _| pressed.borrow_mut().push(name))
            };
            let second = self.focus[1].clone();
            let inert = div()
                .child(button(1, "second"))
                .child(canvas(
                    move |_, window, cx| window.focus(&second, cx),
                    |_, (), _, _| {},
                ))
                .child(deferred(button(2, "third")));
            div()
                .child(button(0, "first"))
                .child(Inert(inert.into_any_element()))
        }
    }

    #[gpui::test]
    fn inert_elements_are_only_drawn(cx: &mut TestAppContext) {
        let pressed = Rc::<RefCell<Vec<_>>>::default();
        let focus = cx.update(|cx| [(); 3].map(|()| cx.focus_handle().tab_stop(true)));
        let window = cx.add_window(|_, _| Buttons {
            focus: focus.clone(),
            pressed: pressed.clone(),
        });
        cx.test_window(window.into())
            .simulate_accessibility_activation();
        let cx = &mut crate::VisualTestContext::from_window(window.into(), cx);
        cx.simulate_resize(size(px(100.), px(100.)));
        cx.update(|window, cx| {
            window.refresh();
            window.draw(cx).clear(cx);
        });
        cx.update(|window, _| assert!(!focus[1].is_focused(window)));

        for y in [10., 30., 50.] {
            cx.simulate_click(point(px(10.), px(y)), Modifiers::default());
        }
        assert_eq!(pressed.take(), ["first"]);

        cx.update(|window, cx| {
            for _ in 0..3 {
                window.focus_next(cx);
                assert!(focus[0].is_focused(window));
            }
            let tree = window.debug_a11y_tree_json().expect("a tree was built");
            assert!(tree.contains("first"));
            assert!(!tree.contains("second") && !tree.contains("third"));
        });
    }
}
