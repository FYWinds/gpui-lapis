use crate::{
    AnyView, App, BorderStyle, Bounds, ContentMask, Element, ElementId, EntityId, GlobalElementId,
    InspectorElementId, InspectorNode, Pixels, Point, Window, px, quad, rgba,
};
use gpui_util::collections::FxHashSet;
use std::ops::Range;

/// Records the elements of each frame into `Frame::inspector_nodes`.
#[derive(Default)]
pub(super) struct InspectorTree {
    enabled: bool,
    /// Follows `enabled` at the start of a frame, so that a frame is recorded whole or not at all.
    recording: Option<Recording>,
}

struct Recording {
    inspector: EntityId,
    /// Views whose elements are left out: the inspector, its tooltips and its drag previews.
    excluded_views: FxHashSet<EntityId>,
    /// Number of recorded elements that are being painted.
    depth: u32,
}

impl Recording {
    /// Whether the element at `path` is left out. The path of every window root and deferred
    /// element starts with the view it comes from.
    fn excludes(&self, path: &[ElementId]) -> bool {
        matches!(path.first(), Some(ElementId::View(view)) if self.excluded_views.contains(view))
    }
}

impl Window {
    /// Starts or stops recording the element tree, which [`Self::inspector_tree`] returns from
    /// the next frame on. Elements are only recorded while the inspector is open. Closing it
    /// stops recording.
    pub fn record_inspector_tree(&mut self, enabled: bool) {
        if self.inspector_tree.enabled != enabled {
            self.inspector_tree.enabled = enabled;
            self.redraw_for_inspector();
        }
    }

    /// The elements painted in the last frame, in paint order, parents before their children.
    /// Empty while recording is off.
    ///
    /// Deferred elements, prompts, drag previews and tooltips follow the window's root element
    /// and have a depth of 0 too. The inspector's own elements are left out.
    ///
    /// The inspector is drawn before the frame is complete, so what it renders from this is one
    /// frame behind. Whenever the elements change, another frame follows in which it catches up.
    /// A cached view in the panel isn't rendered again for that, so don't read the tree there.
    pub fn inspector_tree(&self) -> &[InspectorNode] {
        if self.inspector_tree.enabled {
            &self.rendered_frame.inspector_nodes
        } else {
            &[]
        }
    }

    /// Selects an element like clicking it in picking mode, or clears the selection. Does nothing
    /// while [`Self::inspector`] returns `None`.
    ///
    /// This updates the [`Inspector`](crate::Inspector) entity. Code that is already updating it
    /// can call [`Inspector::select`](crate::Inspector::select) or
    /// [`Inspector::deselect`](crate::Inspector::deselect).
    pub fn inspect(&mut self, id: Option<InspectorElementId>, cx: &mut App) {
        let Some(inspector) = self.inspector.clone() else {
            return;
        };
        inspector.update(cx, |inspector, _| match id {
            Some(id) => inspector.select(id, self),
            None => inspector.deselect(self),
        });
    }

    /// Outlines `bounds` in the window until this is called again or the inspector is toggled.
    pub fn highlight_in_inspector(&mut self, bounds: Option<Bounds<Pixels>>) {
        if self.inspector_highlight != bounds {
            self.inspector_highlight = bounds;
            self.redraw_for_inspector();
        }
    }

    /// Draws another frame, in which cached views may be reused.
    fn redraw_for_inspector(&mut self) {
        if self.invalidator.not_drawing() {
            self.invalidator.set_dirty(
                true,
                #[cfg(feature = "profiler")]
                || self.window_profiler.now(),
            );
        } else {
            self.on_next_frame(|window, _| window.redraw_for_inspector());
        }
    }

    /// Starts or stops recording at the start of a frame.
    pub(super) fn sync_inspector_tree(&mut self) {
        let inspector = self.inspector.as_ref().map(|it| it.entity_id());
        let inspector = inspector.filter(|_| self.inspector_tree.enabled);
        let recorded = self.inspector_tree.recording.as_ref();
        if recorded.map(|recording| recording.inspector) == inspector {
            return;
        }
        self.inspector_tree.recording = inspector.map(|inspector| Recording {
            inspector,
            excluded_views: FxHashSet::from_iter([inspector]),
            depth: 0,
        });
        // Cached views index the nodes that are dropped here, so none can be reused.
        self.rendered_frame.inspector_nodes = Vec::new();
        self.next_frame.inspector_nodes = Vec::new();
        self.refreshing = true;
    }

    /// Draws another frame if the elements of the finished one differ from those the inspector
    /// was drawn with.
    pub(super) fn redraw_if_inspector_tree_changed(&mut self) {
        if self.next_frame.inspector_nodes != self.rendered_frame.inspector_nodes {
            self.redraw_for_inspector();
        }
    }

    /// Whether the element being drawn belongs to the inspector. Only known while recording.
    pub(crate) fn is_drawing_inspector(&self) -> bool {
        let recording = self.inspector_tree.recording.as_ref();
        recording.is_some_and(|recording| recording.excludes(&self.element_id_stack))
    }

    /// Leaves out what `view` draws as a tooltip or a drag preview.
    pub(crate) fn exclude_from_inspector_tree(&mut self, view: &AnyView) {
        if let Some(recording) = &mut self.inspector_tree.recording {
            recording.excluded_views.insert(view.entity_id());
        }
    }

    /// Records `element`, which is about to be painted. Returns whether it is in the tree, in
    /// which case [`Self::pop_inspector_node`] must be called after painting it.
    #[inline]
    pub(crate) fn push_inspector_node<E: Element>(
        &mut self,
        element: &E,
        global_id: Option<&GlobalElementId>,
        inspector_id: Option<&InspectorElementId>,
        bounds: Bounds<Pixels>,
    ) -> bool {
        let Some(recording) = &mut self.inspector_tree.recording else {
            return false;
        };
        if recording.excludes(&self.element_id_stack) {
            return false;
        }
        let Some(kind) = element.inspector_kind() else {
            return false;
        };
        self.next_frame.inspector_nodes.push(InspectorNode {
            id: inspector_id.cloned(),
            kind,
            element_id: global_id.and_then(|id| id.last()).cloned(),
            source_location: element.source_location(),
            bounds,
            depth: recording.depth,
        });
        recording.depth += 1;
        true
    }

    pub(crate) fn pop_inspector_node(&mut self) {
        if let Some(recording) = &mut self.inspector_tree.recording {
            recording.depth -= 1;
        }
    }

    /// Copies what a cached view recorded in the last frame. The view may have moved to another
    /// depth since.
    pub(super) fn reuse_inspector_nodes(&mut self, range: Range<usize>) {
        let nodes = &self.rendered_frame.inspector_nodes[range];
        if let Some(recording) = &self.inspector_tree.recording
            && let Some(root) = nodes.first()
        {
            self.next_frame
                .inspector_nodes
                .extend(nodes.iter().map(|node| InspectorNode {
                    depth: recording.depth + node.depth - root.depth,
                    ..node.clone()
                }));
        }
    }

    /// Paints the highlight, clipped to the part of the window beside the inspector.
    pub(super) fn paint_inspector_highlight(&mut self) {
        let Some(bounds) = self
            .inspector_highlight
            .filter(|_| self.inspector.is_some())
        else {
            return;
        };
        let mask = ContentMask {
            bounds: Bounds::new(Point::default(), self.root_size()),
        };
        self.with_content_mask(Some(mask), |window| {
            window.paint_quad(quad(
                bounds,
                px(0.),
                rgba(0x61afef4d),
                px(1.),
                rgba(0x61afefff),
                BorderStyle::Solid,
            ));
        });
    }
}

#[cfg(test)]
mod tests {
    use crate::{
        AnyView, App, AppContext as _, Bounds, Context, DivInspectorState, Effect, ElementId,
        EmptyView, Entity, InspectorNode, InteractiveElement as _, IntoElement, Length, Modifiers,
        MouseButton, MouseDownEvent, ParentElement as _, Pixels, PlatformInput, Point, Render,
        RenderOnce, StatefulInteractiveElement as _, StyleRefinement, Styled as _, TestAppContext,
        VisualTestContext, Window, anchored, bounds, canvas, deferred, div, point, px,
        randomized_element_tree::{RandomizedElementTree, RandomizedElementTreeConfig},
        rems, rgba, size, svg, with_effect,
    };
    use rand::{Rng as _, rngs::StdRng};
    use std::{cell::RefCell, rc::Rc, time::Duration};

    struct Root {
        top: Pixels,
        /// Puts the cached view one level deeper at the same place.
        wrap: bool,
        cached: Entity<Cached>,
    }

    impl Render for Root {
        fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
            let style = StyleRefinement::default().size(px(50.));
            let cached = self.cached.clone().cached(style).into_any_element();
            let cached = if self.wrap {
                div().child(cached).into_any_element()
            } else {
                cached
            };
            div()
                .id("root")
                .pt(self.top)
                .child(cached)
                .child(svg().size(px(5.)))
        }
    }

    #[derive(Default)]
    struct Cached {
        renders: usize,
    }

    impl Render for Cached {
        fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
            self.renders += 1;
            div()
                .child(Label)
                .child(div().size(px(10.)))
                .child(deferred(anchored().child(div().id("menu").child("item"))))
        }
    }

    #[derive(crate::IntoElement)]
    struct Label;

    impl RenderOnce for Label {
        fn render(self, _: &mut Window, _: &mut App) -> impl IntoElement {
            div().id("label").h(px(20.)).child("text")
        }
    }

    /// The outline of what [`Root`] draws.
    const ROOT_TREE: [&str; 12] = [
        "Root",
        " Div root",
        "  Cached",
        "   Div",
        "    Div label",
        "     Text",
        "    Div",
        "    Deferred",
        "  Svg",
        // Deferred elements are painted last.
        "Anchored",
        " Div menu",
        "  Text",
    ];

    /// Opens a window with an inspector that isn't in picking mode, which would turn off the
    /// caching of views.
    fn open<V: Render>(
        cx: &mut TestAppContext,
        build: impl FnOnce(&mut Context<V>) -> V,
    ) -> (Entity<V>, &mut VisualTestContext) {
        let (view, cx) = cx.add_window_view(|_, cx| build(cx));
        cx.update(|window, cx| {
            window.toggle_inspector(cx);
            let inspector = window.inspector.clone().unwrap();
            inspector.update(cx, |inspector, _| inspector.pick_depth = None);
        });
        (view, cx)
    }

    fn open_root(cx: &mut TestAppContext) -> (Entity<Root>, &mut VisualTestContext) {
        open(cx, |cx| Root {
            top: px(0.),
            wrap: false,
            cached: cx.new(|_| Cached::default()),
        })
    }

    fn draw(cx: &mut VisualTestContext) -> Vec<InspectorNode> {
        cx.update(|window, cx| {
            window.draw(cx).clear(cx);
            window.inspector_tree().to_vec()
        })
    }

    fn record(cx: &mut VisualTestContext) -> Vec<InspectorNode> {
        cx.update(|window, _| window.record_inspector_tree(true));
        draw(cx)
    }

    /// The kind and ID of each node, indented by depth. IDs of views are left out.
    fn outline(nodes: &[InspectorNode]) -> Vec<String> {
        let line = |node: &InspectorNode| {
            let indent = " ".repeat(node.depth as usize);
            match &node.element_id {
                None | Some(ElementId::View(_)) => format!("{indent}{}", node.kind),
                Some(id) => format!("{indent}{} {id}", node.kind),
            }
        };
        nodes.iter().map(line).collect()
    }

    fn find<'a>(nodes: &'a [InspectorNode], id: &'static str) -> &'a InspectorNode {
        let id = Some(ElementId::from(id));
        nodes.iter().find(|node| node.element_id == id).unwrap()
    }

    fn cached_renders(root: &Entity<Root>, cx: &mut VisualTestContext) -> usize {
        root.read_with(cx, |root, cx| root.cached.read(cx).renders)
    }

    fn drag(cx: &mut VisualTestContext, start: Point<Pixels>) {
        let end = start + point(px(0.), px(40.));
        cx.simulate_mouse_down(start, MouseButton::Left, Modifiers::default());
        cx.simulate_mouse_move(end, MouseButton::Left, Modifiers::default());
        assert!(cx.update(|_, cx| cx.has_active_drag()));
    }

    #[gpui::test]
    fn records_elements_in_paint_order(cx: &mut TestAppContext) {
        let (_, cx) = open_root(cx);
        let nodes = record(cx);
        assert_eq!(outline(&nodes), ROOT_TREE);

        let label = find(&nodes, "label");
        assert_eq!(label.bounds.size.height, px(20.));
        assert!(label.id.is_some());
        let source_location = label.source_location.unwrap();
        assert!(source_location.file().ends_with("inspector_tree.rs"));
        let text = nodes.iter().find(|node| node.kind == "Text").unwrap();
        assert_eq!((&text.id, text.source_location), (&None, None));
    }

    #[gpui::test]
    fn records_effects_custom_elements_and_drag_previews(cx: &mut TestAppContext) {
        struct Effects;

        impl Render for Effects {
            fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
                let layer = with_effect(div().child("faded"), Effect::new().opacity(0.5));
                let custom = canvas(|_, _, _| (), |_, _, _, _| ()).size(px(10.));
                div()
                    .id("handle")
                    .size_full()
                    .on_drag((), |_, _, _, cx| cx.new(|_| EmptyView))
                    .child(layer)
                    .child(custom)
            }
        }

        let (_, cx) = open(cx, |_| Effects);
        let mut expected = vec![
            "Effects",
            " Div handle",
            "  WithEffect",
            "   Div",
            "    Text",
            "  Canvas",
        ];
        assert_eq!(outline(&record(cx)), expected);

        drag(cx, point(px(20.), px(100.)));
        expected.extend(["EmptyView", " Empty"]);
        assert_eq!(outline(&draw(cx)), expected);
    }

    #[gpui::test]
    fn reused_views_keep_their_nodes(cx: &mut TestAppContext) {
        let (root, cx) = open_root(cx);
        let recorded = record(cx);
        let renders = cached_renders(&root, cx);
        // Twice, so that copied nodes are copied too.
        for _ in 0..2 {
            assert_eq!(draw(cx), recorded);
        }

        root.update(cx, |root, cx| {
            root.wrap = true;
            cx.notify();
        });
        let wrapped = draw(cx);
        assert_eq!(cached_renders(&root, cx), renders);
        assert_eq!(wrapped.len(), recorded.len() + 1);
        for (name, moved_by) in [("label", 1), ("menu", 0)] {
            let depth = find(&recorded, name).depth + moved_by;
            assert_eq!(find(&wrapped, name).depth, depth);
        }

        root.update(cx, |root, cx| {
            root.top = px(30.);
            cx.notify();
        });
        assert_eq!(
            find(&draw(cx), "label").bounds.origin,
            find(&wrapped, "label").bounds.origin + point(px(0.), px(30.))
        );
    }

    #[gpui::test(iterations = 4)]
    fn reused_nodes_match_a_full_redraw(mut rng: StdRng, cx: &mut TestAppContext) {
        let config = RandomizedElementTreeConfig::new(rng.random(), 48)
            .with_entity_density(0.5)
            .with_cached_views(true);
        let (tree, cx) = open(cx, |cx| RandomizedElementTree::new_with_config(config, cx));
        record(cx);
        // Without the IDs, which depend on how often a list measures its items.
        let draw = |cx: &mut VisualTestContext| -> Vec<_> {
            let nodes = draw(cx).into_iter();
            nodes
                .map(|node| (node.kind, node.element_id, node.bounds, node.depth))
                .collect()
        };
        for _ in 0..16 {
            let mutation = tree.update(cx, |tree, cx| tree.apply_random_mutation(cx));
            let nodes = draw(cx);
            cx.update(|window, _| window.refresh());
            assert_eq!(nodes, draw(cx), "after {mutation:?}");
        }
    }

    #[gpui::test]
    fn the_inspector_catches_up_with_the_tree(cx: &mut TestAppContext) {
        let shown = Rc::new(RefCell::new(Vec::new()));
        cx.update(|cx| {
            let shown = shown.clone();
            cx.set_inspector_renderer(Box::new(move |_, window, _| {
                *shown.borrow_mut() = window.inspector_tree().to_vec();
                div().into_any_element()
            }));
        });
        let (root, cx) = open_root(cx);
        // Draws a frame and those that gpui asks for after it, and returns their number.
        let settle = |cx: &mut VisualTestContext| {
            cx.update(|window, cx| {
                let frames = (1..10).find(|_| {
                    window.draw(cx).clear(cx);
                    window.simulate_next_frame(cx);
                    !window.invalidator.is_dirty()
                });
                assert_eq!(*shown.borrow(), window.inspector_tree());
                frames
            })
        };

        assert_eq!(settle(cx), Some(1));
        cx.update(|window, _| window.record_inspector_tree(true));
        assert_eq!(settle(cx), Some(2));
        assert_eq!(outline(&shown.borrow()), ROOT_TREE);
        assert_eq!(settle(cx), Some(1));

        let renders = cached_renders(&root, cx);
        cx.update(|_, cx| root.update(cx, |root, _| root.wrap = true));
        assert_eq!(settle(cx), Some(2));
        assert_eq!(cached_renders(&root, cx), renders);
    }

    #[gpui::test]
    fn records_only_while_enabled_and_open(cx: &mut TestAppContext) {
        let (_, cx) = open_root(cx);
        assert_eq!(draw(cx), []);
        assert!(!record(cx).is_empty());

        cx.update(|window, _| {
            window.record_inspector_tree(false);
            assert_eq!(window.inspector_tree(), []);
        });
        assert_eq!(draw(cx), []);
        cx.update(|window, _| {
            for frame in [&window.rendered_frame, &window.next_frame] {
                assert_eq!(frame.inspector_nodes.capacity(), 0);
            }
        });

        assert!(!record(cx).is_empty());
        // Closes the inspector, then opens it again.
        for _ in 0..2 {
            cx.update(|window, cx| window.toggle_inspector(cx));
            assert_eq!(draw(cx), []);
        }
    }

    #[gpui::test]
    fn recording_can_start_while_drawing(cx: &mut TestAppContext) {
        struct Recorder;

        impl Render for Recorder {
            fn render(&mut self, window: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
                window.record_inspector_tree(true);
                div()
            }
        }

        let (_, cx) = cx.add_window_view(|_, _| Recorder);
        cx.update(|window, cx| {
            window.toggle_inspector(cx);
            window.draw(cx).clear(cx);
            window.record_inspector_tree(false);
            window.draw(cx).clear(cx);
            window.simulate_next_frame(cx);
            assert!(window.invalidator.is_dirty());
        });
        assert_eq!(outline(&draw(cx)), ["Recorder", " Div"]);
    }

    #[gpui::test]
    fn leaves_out_the_inspector(cx: &mut TestAppContext) {
        cx.update(|cx| {
            cx.set_inspector_renderer(Box::new(|_, _, _| {
                div()
                    .id("panel")
                    .size_full()
                    .tooltip(|_, cx| AnyView::from(cx.new(|_| EmptyView)))
                    .on_drag((), |_, _, _, cx| cx.new(|_| EmptyView))
                    .child(deferred(div().child("popover")))
                    .into_any_element()
            }));
        });
        let (_, cx) = open_root(cx);
        assert_eq!(outline(&record(cx)), ROOT_TREE);

        let panel = cx.update(|window, _| point(window.viewport_size().width - px(20.), px(50.)));
        cx.simulate_mouse_move(panel, None, Modifiers::default());
        cx.executor().advance_clock(Duration::from_secs(1));
        cx.run_until_parked();
        assert_eq!(outline(&draw(cx)), ROOT_TREE);
        assert!(cx.update(|window, _| window.tooltip_bounds.is_some()));

        drag(cx, panel);
        assert_eq!(outline(&draw(cx)), ROOT_TREE);
    }

    #[gpui::test]
    fn inspected_style_can_be_edited_and_reset(cx: &mut TestAppContext) {
        let (_, cx) = open_root(cx);
        let id = find(&record(cx), "label").id.clone();
        let height = |cx: &mut VisualTestContext| find(&draw(cx), "label").bounds.size.height;
        let selected = |cx: &mut VisualTestContext| {
            cx.update(|window, cx| {
                let inspector = window.inspector.as_ref().unwrap().read(cx);
                inspector.active_element_id().cloned()
            })
        };
        let edit = |cx: &mut VisualTestContext| {
            cx.update(|window, cx| {
                window.with_inspector_state::<DivInspectorState, _>(id.as_ref(), cx, |state, _| {
                    let style = &mut state.as_mut().unwrap().base_style;
                    style.size.height = Some(Length::from(px(35.)));
                });
                window.refresh();
            });
        };

        cx.update(|window, cx| window.inspect(id.clone(), cx));
        assert_eq!((selected(cx), height(cx)), (id.clone(), px(20.)));
        edit(cx);
        // Twice, because the edit has to outlast the frame that applies it.
        assert_eq!((height(cx), height(cx)), (px(35.), px(35.)));

        cx.update(|window, cx| {
            let inspector = window.inspector.clone().unwrap();
            inspector.update(cx, |inspector, _| inspector.reset_active_element(window));
        });
        assert_eq!((selected(cx), height(cx)), (id.clone(), px(20.)));
        edit(cx);
        assert_eq!(height(cx), px(35.));

        cx.update(|window, cx| window.inspect(None, cx));
        assert_eq!((selected(cx), height(cx)), (None, px(20.)));
    }

    #[gpui::test]
    fn a_click_that_ends_picking_redraws_the_window(cx: &mut TestAppContext) {
        let (_, cx) = open_root(cx);
        cx.update(|window, cx| {
            let inspector = window.inspector().unwrap();
            inspector.update(cx, |inspector, _| inspector.start_picking());
            window.draw(cx).clear(cx);
            let position = point(px(5.), px(5.));
            window.simulate_mouse_move(position, cx);
            window.draw(cx).clear(cx);

            assert!(inspector.read(cx).active_element_id().is_some());
            let press = MouseDownEvent {
                position,
                ..MouseDownEvent::default()
            };
            window.dispatch_event(PlatformInput::MouseDown(press), cx);
            assert!(!window.is_inspector_picking(cx));
            assert!(window.invalidator.is_dirty());
        });
    }

    #[gpui::test]
    fn highlight_outlines_bounds_beside_the_inspector(cx: &mut TestAppContext) {
        let (root, cx) = open_root(cx);
        let renders = cached_renders(&root, cx);
        // The part of the window that the quads of the highlight cover.
        let highlighted = |cx: &mut VisualTestContext| {
            cx.update(|window, _| {
                let quads = window.rendered_frame.scene.quads.iter();
                quads
                    .filter(|quad| quad.border_color == rgba(0x61afefff).into())
                    .map(|quad| quad.bounds.intersect(&quad.content_mask.bounds))
                    .filter(|visible| !visible.is_empty())
                    .reduce(|all, visible| all.union(&visible))
                    .map(|all| all.map(|it| px(it.0 / window.scale_factor())))
            })
        };
        let highlight = |cx: &mut VisualTestContext, bounds: Option<Bounds<Pixels>>| {
            cx.update(|window, _| window.highlight_in_inspector(bounds));
        };

        assert_eq!(highlighted(cx), None);
        let origin = point(px(10.), px(20.));
        highlight(cx, Some(bounds(origin, size(px(5000.), px(40.)))));
        let inspector_left = cx.update(|window, _| {
            window.viewport_size().width - rems(30.).to_pixels(window.rem_size())
        });
        let visible = Bounds::from_corners(origin, point(inspector_left, px(60.)));
        // Twice, because the highlight stays until it is changed.
        assert_eq!(highlighted(cx), Some(visible));
        assert_eq!(highlighted(cx), Some(visible));

        highlight(cx, None);
        assert_eq!(highlighted(cx), None);
        assert_eq!(cached_renders(&root, cx), renders);

        // Closes the inspector, then opens it again.
        for _ in 0..2 {
            highlight(cx, Some(visible));
            cx.update(|window, cx| window.toggle_inspector(cx));
            assert_eq!(highlighted(cx), None);
        }
    }
}
