<script setup lang="ts">
/**
 * The complete curriculum with each item's status, rendered from
 * curriculum.ts (the same data as the sidebar).
 */
import { onMounted, onUnmounted, ref } from 'vue'
import { withBase } from 'vitepress'
import { parts, partItems, visualLab, type Item } from '../../curriculum'
import { PROGRESS_EVENT, loadCompleted } from '../progress'

const completed = ref<Set<string>>(new Set())
const refresh = (): void => {
  completed.value = loadCompleted()
}
onMounted(() => {
  refresh()
  window.addEventListener(PROGRESS_EVENT, refresh)
  window.addEventListener('storage', refresh)
})
onUnmounted(() => {
  window.removeEventListener(PROGRESS_EVENT, refresh)
  window.removeEventListener('storage', refresh)
})

type Status = 'completed' | 'available' | 'upcoming'
function status(item: Item): Status {
  if (!item.link) return 'upcoming'
  return completed.value.has(item.link) ? 'completed' : 'available'
}
const label: Record<Status, string> = { completed: 'Completed', available: 'Available', upcoming: 'Upcoming' }

/** Plain counts per part, for orientation. These are not progress percentages. */
function written(partIndex: number): string {
  const items = partItems(parts[partIndex])
  return `${items.filter((i) => i.link).length} of ${items.length} items written`
}
</script>

<template>
  <div class="roadmap">
    <section v-for="(part, pi) in parts" :key="part.id" class="roadmap-part">
      <h2 :id="`part-${part.id.toLowerCase()}`">Part {{ part.id }} · {{ part.title }}</h2>
      <p class="roadmap-meta">
        <span>{{ part.goal }}</span>
        <span>Release {{ part.release }}</span>
        <span>{{ written(pi) }}</span>
      </p>
      <div class="roadmap-tracks">
        <div v-for="group in part.groups" :key="group.title" class="roadmap-track">
          <h3>{{ group.title }}</h3>
          <ol :class="{ plain: !group.numbered }">
            <li v-for="item in group.items" :key="item.title" :class="`is-${status(item)}`">
              <a v-if="item.link" :href="withBase(item.link)">{{ item.title }}</a>
              <span v-else>{{ item.title }}</span>
              <span class="roadmap-status">{{ label[status(item)] }}</span>
            </li>
          </ol>
        </div>
        <div v-if="part.checkpoint" class="roadmap-track">
          <h3>Checkpoint</h3>
          <ol class="plain">
            <li :class="`is-${status(part.checkpoint)}`">
              <a v-if="part.checkpoint.link" :href="withBase(part.checkpoint.link)">{{ part.checkpoint.title }}</a>
              <span v-else>{{ part.checkpoint.title }}</span>
              <span class="roadmap-status">{{ label[status(part.checkpoint)] }}</span>
            </li>
          </ol>
        </div>
      </div>
    </section>

    <section class="roadmap-part">
      <h2 id="visual-laboratory">Visual Laboratory</h2>
      <div class="roadmap-tracks">
        <div class="roadmap-track">
          <ol class="plain">
            <li
              v-for="item in visualLab.items.filter((i) => i.title !== 'Overview')"
              :key="item.title"
              :class="`is-${item.link ? 'available' : 'upcoming'}`"
            >
              <a v-if="item.link" :href="withBase(item.link)">{{ item.title }}</a>
              <span v-else>{{ item.title }}</span>
              <span class="roadmap-status">{{ item.link ? 'Available' : 'Upcoming' }}</span>
            </li>
          </ol>
        </div>
      </div>
    </section>
  </div>
</template>

<style scoped>
.roadmap-part {
  margin-top: 2.5rem;
}
.roadmap-part h2 {
  margin-top: 0;
  padding-top: 1.5rem;
}
.roadmap-meta {
  display: flex;
  flex-wrap: wrap;
  gap: 0.25rem 1.25rem;
  margin: 0.5rem 0 1rem;
  font-size: 0.875rem;
  color: var(--vp-c-text-2);
}
.roadmap-tracks {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(260px, 1fr));
  gap: 1rem 2rem;
}
.roadmap-track h3 {
  margin: 0 0 0.5rem;
  font-size: 0.8rem;
  text-transform: uppercase;
  letter-spacing: 0.08em;
  color: var(--vp-c-text-2);
  font-family: var(--vp-font-family-base);
}
.roadmap-track ol {
  margin: 0;
  padding-left: 1.5rem;
}
.roadmap-track ol.plain {
  list-style: none;
  padding-left: 0;
}
.roadmap-track li {
  display: flex;
  justify-content: space-between;
  gap: 0.75rem;
  margin: 0.15rem 0;
  line-height: 1.5;
}
.roadmap-track ol:not(.plain) li {
  display: list-item;
}
.roadmap-track ol:not(.plain) li .roadmap-status {
  float: right;
}
.roadmap-status {
  flex-shrink: 0;
  font-size: 0.72rem;
  font-weight: 600;
  text-transform: uppercase;
  letter-spacing: 0.05em;
  padding: 0.05rem 0.45rem;
  border-radius: 999px;
  align-self: center;
}
.is-available .roadmap-status {
  color: var(--vp-c-brand-1);
  background: var(--vp-c-brand-soft);
}
.is-completed .roadmap-status {
  color: var(--deriva-completed);
  background: var(--deriva-completed-soft);
}
.is-upcoming {
  color: var(--vp-c-text-3);
}
.is-upcoming .roadmap-status {
  color: var(--vp-c-text-3);
  border: 1px solid var(--vp-c-divider);
}
</style>
