//! Measures the GPU time of frames with timestamp queries.

use std::{collections::VecDeque, time::Duration};

use anyhow::{Context, Result};
use gpui::FrameId;
use windows::Win32::Foundation::S_OK;
use windows::Win32::Graphics::Direct3D11::{
    D3D11_ASYNC_GETDATA_DONOTFLUSH, D3D11_QUERY, D3D11_QUERY_DATA_TIMESTAMP_DISJOINT,
    D3D11_QUERY_DESC, D3D11_QUERY_TIMESTAMP, D3D11_QUERY_TIMESTAMP_DISJOINT, ID3D11Asynchronous,
    ID3D11DeviceContext, ID3D11Query,
};
use windows::core::Interface;

/// Maximum number of frames whose queries are pending. Further frames are not
/// measured.
const MAX_PENDING: usize = 8;

/// The time of each measured frame, once the GPU has finished it.
pub(crate) struct GpuTimer {
    context: ID3D11DeviceContext,
    /// Oldest first.
    pending: VecDeque<(FrameId, TimeQueries)>,
    free: Vec<TimeQueries>,
}

impl GpuTimer {
    pub(crate) fn new(context: ID3D11DeviceContext) -> Self {
        Self {
            context,
            pending: VecDeque::new(),
            free: Vec::new(),
        }
    }

    /// Starts to measure a frame. `None` if too many are unfinished.
    pub(crate) fn begin(&mut self) -> Result<Option<TimeQueries>> {
        if self.pending.len() >= MAX_PENDING {
            return Ok(None);
        }
        let queries = match self.free.pop() {
            Some(queries) => queries,
            None => TimeQueries::new(&self.context)?,
        };
        queries.begin(&self.context);
        Ok(Some(queries))
    }

    /// Ends what `begin` started. The time is reported for `frame`, or for none
    /// if the frame was not presented.
    pub(crate) fn end(&mut self, queries: TimeQueries, frame: Option<FrameId>) {
        queries.end(&self.context);
        match frame {
            Some(frame) => self.pending.push_back((frame, queries)),
            None => self.free.push(queries),
        }
    }

    /// Takes the times that arrived since the last call, without waiting.
    pub(crate) fn take(&mut self) -> Vec<(FrameId, Duration)> {
        let mut times = Vec::new();
        while let Some((frame, queries)) = self.pending.front() {
            match queries.read(&self.context, false) {
                Ok(None) => break,
                Ok(Some(FrameTime(time))) => times.extend(time.map(|time| (*frame, time))),
                // The device was lost.
                Err(error) => log::error!("{error:#}"),
            }
            let queries = self.pending.pop_front().map(|(_, queries)| queries);
            self.free.extend(queries);
        }
        times
    }
}

/// The queries around one frame.
pub(crate) struct TimeQueries {
    /// Makes the timestamps comparable and reports their frequency.
    disjoint: ID3D11Query,
    start: ID3D11Query,
    end: ID3D11Query,
}

/// `None` if the timestamps can't be compared, for example because the GPU
/// clock changed.
pub(crate) struct FrameTime(pub(crate) Option<Duration>);

impl TimeQueries {
    pub(crate) fn new(context: &ID3D11DeviceContext) -> Result<Self> {
        Ok(Self {
            disjoint: create_query(context, D3D11_QUERY_TIMESTAMP_DISJOINT)?,
            start: create_query(context, D3D11_QUERY_TIMESTAMP)?,
            end: create_query(context, D3D11_QUERY_TIMESTAMP)?,
        })
    }

    /// Has to be followed by [`Self::end`] on the same context.
    pub(crate) fn begin(&self, context: &ID3D11DeviceContext) {
        // SAFETY: the queries were created on this context's device.
        unsafe {
            context.Begin(&self.disjoint);
            context.End(&self.start);
        }
    }

    pub(crate) fn end(&self, context: &ID3D11DeviceContext) {
        // SAFETY: `begin` began the disjoint query on this context.
        unsafe {
            context.End(&self.end);
            context.End(&self.disjoint);
        }
    }

    /// Returns `None` if the GPU hasn't finished the frame yet. `flush` submits
    /// pending commands, so that a frame being waited for can finish.
    pub(crate) fn read(
        &self,
        context: &ID3D11DeviceContext,
        flush: bool,
    ) -> Result<Option<FrameTime>> {
        // The disjoint query ends last, so once it's ready the others are too.
        let disjoint: Option<D3D11_QUERY_DATA_TIMESTAMP_DISJOINT> =
            query_data(context, &self.disjoint, flush)?;
        let Some(disjoint) = disjoint else {
            return Ok(None);
        };
        let start: Option<u64> = query_data(context, &self.start, flush)?;
        let end: Option<u64> = query_data(context, &self.end, flush)?;
        let (Some(start), Some(end)) = (start, end) else {
            return Ok(None);
        };
        let is_comparable = !disjoint.Disjoint.as_bool() && disjoint.Frequency > 0 && end >= start;
        Ok(Some(FrameTime(is_comparable.then(|| {
            Duration::from_secs_f64((end - start) as f64 / disjoint.Frequency as f64)
        }))))
    }
}

pub(crate) fn create_query(
    context: &ID3D11DeviceContext,
    query: D3D11_QUERY,
) -> Result<ID3D11Query> {
    let desc = D3D11_QUERY_DESC {
        Query: query,
        MiscFlags: 0,
    };
    let mut query = None;
    // SAFETY: every device context belongs to a device, `desc` is a valid query
    // description, and `CreateQuery` writes the new query to `query`.
    unsafe { context.GetDevice()?.CreateQuery(&desc, Some(&mut query))? };
    query.context("creating a GPU query")
}

/// Returns a query's result, which has to be a `T`, or `None` while the GPU is
/// still working on it.
pub(crate) fn query_data<T: Default>(
    context: &ID3D11DeviceContext,
    query: &ID3D11Query,
    flush: bool,
) -> Result<Option<T>> {
    let mut data = T::default();
    let flags = if flush {
        0
    } else {
        D3D11_ASYNC_GETDATA_DONOTFLUSH.0 as u32
    };
    let query: ID3D11Asynchronous = query.cast()?;
    // SAFETY: `data` is a `T`, the result type of this query, and lives for the
    // whole call. The wrapper in `windows` maps `S_FALSE` (not ready yet) to
    // `Ok`, so this calls through the vtable to see it.
    let result = unsafe {
        (Interface::vtable(context).GetData)(
            Interface::as_raw(context),
            query.as_raw(),
            (&raw mut data).cast(),
            std::mem::size_of::<T>() as u32,
            flags,
        )
    };
    result.ok().context("reading a GPU query")?;
    Ok((result == S_OK).then_some(data))
}
