gpui_platform_windows: Keep apps running when the graphics device is lost or
can't be created at the start. Windows are drawn again once there is a device,
on another GPU or the CPU if it takes long, instead of the app panicking.
