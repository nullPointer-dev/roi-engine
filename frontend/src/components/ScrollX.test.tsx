import { fireEvent, render } from "@testing-library/react";
import { describe, expect, it } from "vitest";

import { ScrollX } from "./ScrollX";

function size(el: HTMLElement, scrollWidth: number, clientWidth: number) {
  Object.defineProperty(el, "scrollWidth", { configurable: true, value: scrollWidth });
  Object.defineProperty(el, "clientWidth", { configurable: true, value: clientWidth });
}

describe("a row that scrolls sideways", () => {
  it("marks the side that has more to show, and nothing when it fits", () => {
    const { container } = render(
      <ScrollX as="nav" aria-label="Sections">
        <a href="#a">A tab</a>
      </ScrollX>,
    );
    const nav = container.querySelector("nav")!;
    expect(nav.className).toBe("wrap-x");
    size(nav, 600, 300);
    fireEvent.scroll(nav);
    expect(nav.hasAttribute("data-more-end")).toBe(true);
    expect(nav.hasAttribute("data-more-start")).toBe(false);
    nav.scrollLeft = 300; // at the end: more only at the start
    fireEvent.scroll(nav);
    expect(nav.hasAttribute("data-more-end")).toBe(false);
    expect(nav.hasAttribute("data-more-start")).toBe(true);
    size(nav, 300, 300); // it fits: no edge
    fireEvent.scroll(nav);
    expect(nav.hasAttribute("data-more-start")).toBe(false);
    expect(nav.hasAttribute("data-more-end")).toBe(false);
  });
});
