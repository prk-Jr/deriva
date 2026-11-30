/** A play/pause timer shared by the step-through instruments. */
import { onBeforeUnmount, ref, type Ref } from 'vue'

export interface Player {
  readonly playing: Ref<boolean>
  play: () => void
  pause: () => void
  toggle: () => void
}

/** Calls `tick` every `milliseconds` until it returns false or `pause` is called. */
export function usePlayer(tick: () => boolean, milliseconds: number): Player {
  const playing = ref(false)
  let timer: ReturnType<typeof setInterval> | undefined
  const pause = (): void => {
    if (timer !== undefined) clearInterval(timer)
    timer = undefined
    playing.value = false
  }
  const play = (): void => {
    if (playing.value) return
    playing.value = true
    timer = setInterval(() => {
      if (!tick()) pause()
    }, milliseconds)
  }
  onBeforeUnmount(pause)
  return { playing, play, pause, toggle: () => (playing.value ? pause() : play()) }
}
