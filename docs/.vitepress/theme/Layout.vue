<script setup lang="ts">
/**
 * Wraps the default VitePress layout to add:
 *  - a status legend above the sidebar,
 *  - the "Mark complete" checkbox at the end of every trackable page
 *    (lessons, practice, experiments and checkpoints),
 *  - sidebar ✓ marks for completed lessons.
 */
import DefaultTheme from 'vitepress/theme'
import { computed, onMounted, onUnmounted } from 'vue'
import { useData, useRoute } from 'vitepress'
import { trackables } from '../curriculum'
import LessonComplete from './components/LessonComplete.vue'
import { PROGRESS_EVENT, normalisePath, renderSidebarProgress } from './progress'

const { Layout } = DefaultTheme
const route = useRoute()
const { site } = useData()
const lessons = new Set(trackables().map((t) => t.link))
const lessonPath = computed(() => normalisePath(route.path, site.value.base))
const isLesson = computed(() => lessons.has(lessonPath.value))

onMounted(() => {
  renderSidebarProgress()
  window.addEventListener(PROGRESS_EVENT, renderSidebarProgress)
  // Another tab may change progress.
  window.addEventListener('storage', renderSidebarProgress)
})
onUnmounted(() => {
  window.removeEventListener(PROGRESS_EVENT, renderSidebarProgress)
  window.removeEventListener('storage', renderSidebarProgress)
})
</script>

<template>
  <Layout>
    <template #sidebar-nav-before>
      <div class="dv-legend-title">Lesson status</div>
      <div class="dv-legend" aria-label="Lesson status legend">
        <span class="dv-legend-item"><span class="dv-item dv-available"></span>Available</span>
        <span class="dv-legend-item"><span class="dv-item dv-legend-done"></span>Completed</span>
        <span class="dv-legend-item"><span class="dv-item dv-upcoming"></span>Upcoming</span>
      </div>
    </template>
    <template #doc-footer-before>
      <LessonComplete v-if="isLesson" :key="lessonPath" :path="lessonPath" />
    </template>
  </Layout>
</template>
